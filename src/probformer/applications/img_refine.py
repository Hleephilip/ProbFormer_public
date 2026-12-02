import math
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from ..backbones.sd3 import guided_variance, propagate_suffix, validate_sd3
from ..moments.diagonal import PairedMomentState, _cov, _var
from ..moments.noise import auxiliary_seed, sample_noise


def top_mask(score, fraction):
    if score.ndim != 3 or not 0 < fraction <= 1:
        raise ValueError("Expected [B,H,W] score and fraction in (0,1].")
    if not bool(torch.isfinite(score).all()):
        raise FloatingPointError("Nonfinite patch score.")
    flat = score.flatten(1)
    order = torch.argsort(flat, descending=True, stable=True)
    selected = torch.zeros_like(flat, dtype=torch.bool)
    selected.scatter_(1, order[:, : math.ceil(fraction * flat.shape[1])], True)
    return selected.reshape_as(score)


def output_uncertainty_score(variance, patch, resolution="patch"):
    """Read output standard deviations; retain channels as one spatial decision."""
    sensitivity = torch.sqrt(variance).mean(1, keepdim=True)
    if resolution == "patch":
        return F.avg_pool2d(sensitivity, patch, patch).squeeze(1)
    if resolution == "latent":
        return sensitivity.squeeze(1)
    raise ValueError(f"Unknown mask resolution: {resolution}")


def inject_clean_update(latent, center, proposal, sigma, mask, strength):
    # Preserve the current noise residual: z = (1-sigma) * center + sigma * e.
    # Only replace the selected clean component; do not reset scheduler/RNG.
    update = (1 - sigma) * strength * mask[:, None] * (proposal.float() - center.float())
    return (latent.float() + update).to(latent.dtype)


@dataclass
class PairedStatistics:
    count: int = 0
    mean: torch.Tensor | None = None
    m2: torch.Tensor | None = None
    co_m2: torch.Tensor | None = None

    def update(self, value):
        value = value.float()
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError("Nonfinite candidate activation.")
        if value.shape[0] != 2:
            raise ValueError("Expected one unconditional/conditional pair.")
        self.count += 1
        if self.mean is None:
            self.mean = value.clone()
            self.m2 = torch.zeros_like(value)
            self.co_m2 = torch.zeros_like(value[:1])
            return
        delta = value - self.mean
        self.mean.add_(delta / self.count)
        residual = value - self.mean
        self.m2.add_(delta * residual)
        self.co_m2.add_(0.5 * (delta[:1] * residual[1:] + delta[1:] * residual[:1]))

    def state(self, representative):
        if self.count < 2:
            raise ValueError("At least two candidates are required.")
        vu, vc = (self.m2 / (self.count - 1)).chunk(2)
        covariance = _cov(self.co_m2 / (self.count - 1), vc, vu)
        uncond, cond = representative.chunk(2)
        return PairedMomentState(cond, _var(vc), uncond, _var(vu), covariance)


def context(model, latent, timestep, prompt, pooled):
    paired = torch.cat((latent, latent))
    times = timestep.expand(2).to(device=latent.device)
    image = model.pos_embed(paired)
    text = model.context_embedder(prompt)
    temb = model.time_text_embed(times, pooled)
    return image, text, temb


def prefix(model, latent, timestep, prompt, pooled, boundary):
    image, text, temb = context(model, latent, timestep, prompt, pooled)
    for block in model.transformer_blocks[:boundary]:
        text, image = block(image, text, temb)
    return image, text, temb


def native_paired_prediction(model, latent, timestep, prompt, pooled, boundary=None):
    """Native output velocities ordered unconditional, conditional; optional prefix capture."""
    captured = {}
    handle = None
    if boundary is not None and boundary > 0:

        def capture(_module, _args, output):
            captured["text"], captured["image"] = output

        handle = model.transformer_blocks[boundary - 1].register_forward_hook(capture)
    try:
        velocity = model(
            hidden_states=torch.cat((latent, latent)),
            timestep=timestep.expand(2),
            encoder_hidden_states=prompt,
            pooled_projections=pooled,
            return_dict=False,
        )[0]
    finally:
        if handle is not None:
            handle.remove()
    if boundary == 0:
        captured["image"], captured["text"], _ = context(model, latent, timestep, prompt, pooled)
    return velocity, captured


def native_prediction(model, latent, timestep, prompt, pooled, guidance, boundary=None):
    velocity, captured = native_paired_prediction(model, latent, timestep, prompt, pooled, boundary)
    vu, vc = velocity.chunk(2)
    return vu + guidance * (vc - vu), captured


class ImageRefinement:
    def __init__(self, seed, boundary, fraction):
        self.seed = seed
        self.boundary = boundary
        self.fraction = fraction

    @torch.inference_mode()
    def __call__(self, pipe, step, timestep, tensors):
        total = len(pipe.scheduler.timesteps)
        if step >= min(math.ceil(0.1 * total), total - 1):
            return tensors
        model = pipe.transformer
        validate_sd3(model)
        latent = tensors["latents"]
        sigma = float(pipe.scheduler.sigmas[step + 1])
        timestep = pipe.scheduler.timesteps[step + 1]
        prompt, pooled = tensors["prompt_embeds"], tensors["pooled_prompt_embeds"]
        guidance = pipe.guidance_scale
        boundary = math.floor(self.boundary * len(model.transformer_blocks))
        velocity, anchors = native_prediction(
            model, latent, timestep, prompt, pooled, guidance, boundary
        )
        center = latent.float() - sigma * velocity.float()
        image_stats, text_stats = PairedStatistics(), PairedStatistics()
        for index in range(4):
            seed = auxiliary_seed(self.seed, step, 0, "statistics", index)
            candidate = ((1 - sigma) * center + sigma * sample_noise(latent, seed).float()).to(
                latent.dtype
            )
            image, text, embedding = prefix(model, candidate, timestep, prompt, pooled, boundary)
            image_stats.update(image)
            text_stats.update(text)
        output, _ = propagate_suffix(
            model,
            image_stats.state(anchors["image"]),
            text_stats.state(anchors["text"]),
            embedding,
            boundary,
            *latent.shape[-2:],
            64,
        )
        patch = model.config.patch_size
        score = output_uncertainty_score(guided_variance(output, guidance), patch)
        mask = top_mask(score, self.fraction).repeat_interleave(patch, -2).repeat_interleave(patch, -1)
        seed = auxiliary_seed(self.seed, step, 0, "correction")
        noisy = ((1 - sigma) * center + sigma * sample_noise(latent, seed).float()).to(latent.dtype)
        correction, _ = native_prediction(model, noisy, timestep, prompt, pooled, guidance)
        proposal = noisy.float() - sigma * correction.float()
        tensors["latents"] = inject_clean_update(latent, center, proposal, sigma, mask, 1)
        return tensors
