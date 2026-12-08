"""Text-to-video sampling with Wan2.1-1.3B or Wan2.2-A14B."""

import hashlib
import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel
from diffusers.utils import is_ftfy_available

from ..backbones.wan import capture_boundary, native_prefix, prepare_context, propagate_suffix
from ..moments.diagonal import _cov, _var
from .img_refine import PairedStatistics


class _WanPipeline(WanPipeline):
    @property
    def _execution_device(self):
        # Prompt encoding and VAE decoding use this device in their own stages.
        return self.transformer.device


def _noise(reference, seed, outer, stream, index=0):
    key = f"{stream}:{seed}:{outer}:0:{index}".encode()
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63 - 1)
    rng = torch.Generator(reference.device).manual_seed(value)
    return torch.randn(reference.shape, dtype=reference.dtype, device=reference.device, generator=rng)


def _predict(model, latent, timestep, prompts, scale, boundary=0, anchors=None):
    predictions = []
    for name, text in zip(("cond", "uncond"), prompts):
        capture = nullcontext() if anchors is None else capture_boundary(model, boundary, anchors, name)
        with capture, model.cache_context(name):
            prediction = model(
                hidden_states=latent.to(model.patch_embedding.weight.dtype),
                timestep=timestep,
                encoder_hidden_states=text,
                return_dict=False,
            )[0]
        predictions.append(prediction)
    cond, uncond = predictions
    return uncond + scale * (cond - uncond)


def _patch_mask(variances, scale, patch_size, fraction):
    vc, vu, cross = variances
    cross = _cov(cross, vc, vu)
    variance = _var(scale**2 * vc + (1 - scale) ** 2 * vu + 2 * scale * (1 - scale) * cross)
    score = F.avg_pool3d(variance.sqrt().mean(1, keepdim=True), patch_size, patch_size).squeeze(1)
    flat = score.flatten(-2)
    count = math.ceil(fraction * flat.shape[-1])
    order = torch.argsort(flat, dim=-1, descending=True, stable=True)
    selected = torch.zeros_like(flat, dtype=torch.bool)
    selected.scatter_(-1, order[..., :count], True)
    mask = selected.reshape_as(score)
    for dim, repeats in enumerate(patch_size, start=1):
        mask = mask.repeat_interleave(repeats, dim)
    return mask.unsqueeze(1)


def _refine(
    model, latent, timestep, sigma, prompts, scale, seed, step, boundary_fraction, mask_fraction, backend
):
    boundary = math.floor(boundary_fraction * len(model.blocks))
    anchors = {}
    velocity = _predict(model, latent, timestep, prompts, scale, boundary, anchors)
    center = latent.float() - sigma * velocity.float()
    context = prepare_context(model, latent, timestep, *prompts)
    statistics = PairedStatistics()
    for index in range(4):
        noise = _noise(center, seed, step, "candidate", index)
        candidate = (1 - sigma) * center + sigma * noise
        cond = native_prefix(model, candidate, context, boundary, "cond")
        uncond = native_prefix(model, candidate, context, boundary, "uncond")
        statistics.update(torch.cat((uncond, cond)))
    state = statistics.state(torch.cat((anchors["uncond"], anchors["cond"])))
    del statistics, anchors, uncond, cond
    variances = propagate_suffix(model, state, context, boundary, backend)
    mask = _patch_mask(variances, scale, context.patch_size, mask_fraction)
    noisy = (1 - sigma) * center + sigma * _noise(latent, seed, step, "clean-correction-v1")
    velocity = _predict(model, noisy.to(latent.dtype), timestep, prompts, scale)
    proposal = noisy.float() - sigma * velocity.float()
    return (latent.float() + (1 - sigma) * mask * (proposal - center)).to(latent.dtype)


class VideoRefinement:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    @classmethod
    def from_pretrained(cls, checkpoint, *, local_files_only=False):
        if not torch.cuda.is_available():
            raise RuntimeError("Wan video generation requires a CUDA GPU.")
        if not is_ftfy_available():
            raise ImportError(
                "Wan prompt encoding requires ftfy. Install the video extra with pip install '.[video]'."
            )
        options = {"local_files_only": local_files_only}
        index = WanPipeline.load_config(checkpoint, **options)
        dual = index.get("transformer_2") not in (None, [None, None])
        expected = (40, 40, 128) if dual else (30, 12, 128)
        for subfolder in ("transformer", "transformer_2") if dual else ("transformer",):
            config = WanTransformer3DModel.load_config(checkpoint, subfolder=subfolder, **options)
            architecture = tuple(
                config.get(k) for k in ("num_layers", "num_attention_heads", "attention_head_dim")
            )
            if (
                architecture != expected
                or config.get("image_dim") is not None
                or config.get("added_kv_proj_dim") is not None
                or config.get("in_channels") != 16
                or index.get("boundary_ratio") != (0.875 if dual else None)
                or index.get("expand_timesteps", False)
            ):
                raise ValueError("Expected Wan2.1-T2V-1.3B or Wan2.2-T2V-A14B in Diffusers format.")
        vae = AutoencoderKLWan.from_pretrained(
            checkpoint, subfolder="vae", torch_dtype=torch.float32, **options
        )
        pipe = _WanPipeline.from_pretrained(checkpoint, vae=vae, torch_dtype=torch.bfloat16, **options)
        return cls(pipe)

    def _expert(self, timestep):
        pipe = self.pipeline
        if pipe.transformer_2 is not None:
            switch = pipe.config.boundary_ratio * pipe.scheduler.config.num_train_timesteps
            if timestep < switch:
                return pipe.transformer_2, 3.0
        return pipe.transformer, 4.0

    def _sample(
        self,
        prompt,
        seed,
        method,
        boundary_fraction,
        mask_fraction,
        height,
        width,
        num_frames,
        steps,
        backend,
    ):
        pipe = self.pipeline
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device).manual_seed(seed)
        pipe.text_encoder.to(device)
        try:
            prompts = pipe.encode_prompt(
                prompt=prompt,
                negative_prompt="low quality",
                do_classifier_free_guidance=True,
                num_videos_per_prompt=1,
                max_sequence_length=512,
                device=device,
            )
        finally:
            pipe.text_encoder.to("cpu")
        experts = (
            [pipe.transformer] if pipe.transformer_2 is None else [pipe.transformer, pipe.transformer_2]
        )
        try:
            for expert in experts:
                expert.to(device)
            if method == "base":
                return pipe(
                    prompt_embeds=prompts[0],
                    negative_prompt_embeds=prompts[1],
                    height=height,
                    width=width,
                    num_frames=num_frames,
                    num_inference_steps=steps,
                    guidance_scale=4.0,
                    guidance_scale_2=3.0 if pipe.transformer_2 is not None else None,
                    generator=generator,
                    output_type="latent",
                ).frames
            prompts = tuple(text.to(pipe.transformer.dtype) for text in prompts)
            scheduler = pipe.scheduler
            scheduler.set_timesteps(steps, device=device)
            times, sigmas = scheduler.timesteps, scheduler.sigmas
            latent = pipe.prepare_latents(
                1,
                pipe.transformer.config.in_channels,
                height,
                width,
                num_frames,
                torch.float32,
                device,
                generator,
                None,
            )
            refine_until = min(math.ceil(0.1 * len(times)), len(times) - 1)
            for step, time in enumerate(pipe.progress_bar(times)):
                model, scale = self._expert(time)
                prediction = _predict(model, latent, time.expand(1), prompts, scale)
                latent = latent + (sigmas[step + 1] - sigmas[step]) * prediction
                if step < refine_until:
                    next_time = times[step + 1]
                    model, scale = self._expert(next_time)
                    latent = _refine(
                        model,
                        latent,
                        next_time.expand(1),
                        sigmas[step + 1],
                        prompts,
                        scale,
                        seed,
                        step,
                        boundary_fraction,
                        mask_fraction,
                        backend,
                    )
            return latent
        finally:
            for expert in experts:
                expert.to("cpu")

    def _decode(self, latent):
        pipe = self.pipeline
        vae = pipe.vae.to(latent.device)
        try:
            latent = latent.to(vae.dtype)
            mean = latent.new_tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1)
            inv_std = 1.0 / latent.new_tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1)
            frames = vae.decode(latent / inv_std + mean, return_dict=False)[0]
            return pipe.video_processor.postprocess_video(frames, output_type="np")[0]
        finally:
            vae.to("cpu")

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        seed=0,
        *,
        method="probformer",
        boundary_fraction=0.25,
        mask_fraction=0.2,
        attention_backend="reference",
    ):
        """Generate one 81-frame RGB float array in [0, 1], ordered [T,H,W,C]."""
        if not isinstance(prompt, str):
            raise TypeError("Expected one text prompt.")
        if method not in ("base", "probformer"):
            raise ValueError("method must be base or probformer")
        if not 0 <= boundary_fraction <= 1 or not 0 < mask_fraction <= 1:
            raise ValueError("Expected boundary in [0,1] and mask fraction in (0,1].")
        if attention_backend not in ("reference", "tiled_tf32x3"):
            raise ValueError("Unknown Wan attention backend.")
        latent = self._sample(
            prompt, seed, method, boundary_fraction, mask_fraction, 480, 832, 81, 40, attention_backend
        )
        return self._decode(latent)
