import math
from contextlib import contextmanager
import torch
from diffusers import FluxPipeline
from ..moments.diagonal import _var
from ..moments.noise import auxiliary_seed, sample_noise
from ..backbones.flux import (
    GainCache,
    Moment,
    blocks,
    native_prediction,
    prefix,
    propagate_block,
    validate_flux,
)


class Statistics:
    def __init__(self):
        self.count = 0
        self.mean = self.m2 = None

    def update(self, value):
        value = value.float()
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError("Nonfinite FLUX candidate output.")
        self.count += 1
        if self.mean is None:
            self.mean, self.m2 = value.clone(), torch.zeros_like(value)
        else:
            delta = value - self.mean
            self.mean.add_(delta / self.count)
            self.m2.add_(delta * (value - self.mean))

    def variance(self):
        if self.count < 2:
            raise ValueError("At least two candidates are required.")
        return _var(self.m2 / (self.count - 1))


def model_kwargs(kwargs, latent=None, timestep=None):
    required = (
        "hidden_states",
        "timestep",
        "guidance",
        "pooled_projections",
        "encoder_hidden_states",
        "txt_ids",
        "img_ids",
    )
    if kwargs.get("joint_attention_kwargs"):
        raise ValueError("Custom joint attention conditioning is unsupported.")
    if any(
        kwargs.get(key) is not None
        for key in ("controlnet_block_samples", "controlnet_single_block_samples")
    ):
        raise ValueError("ControlNet is unsupported.")
    result = {key: kwargs[key] for key in required}
    if latent is not None:
        result["hidden_states"] = latent
    if timestep is not None:
        result["timestep"] = (
            timestep.expand(result["hidden_states"].shape[0]).to(result["hidden_states"].dtype) / 1000
        )
    return result


class ImageDiversification:
    def __init__(self, pipe, seed):
        self.pipe = pipe
        self.seed = seed
        self.token_seed = self.candidate_seed = 0
        self.height = self.width = 512
        self.prediction_steps = (1, 2, 3)
        self.initial_depth = math.floor(0.1 * len(blocks(pipe.transformer)))
        self.sample_block = 28
        self.candidates = 4
        self.strength = 15
        self.query_chunk = 64
        self.reference = False
        self.gains = GainCache()
        self._busy = False
        self._index = 0

    def __enter__(self):
        validate_flux(self.pipe.transformer)
        self.handle = self.pipe.transformer.register_forward_hook(self._capture, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
        self.gains.clear()

    @contextmanager
    def auxiliary(self, latent):
        previous, self._busy = self._busy, True
        try:
            with torch.random.fork_rng(devices=[latent.device.index] if latent.is_cuda else []):
                yield
        finally:
            self._busy = previous
            self.gains.clear()

    def noise(self, latent, seed):
        unpacked = FluxPipeline._unpack_latents(
            latent, self.height, self.width, self.pipe.vae_scale_factor
        )
        noise = sample_noise(unpacked, seed)
        return FluxPipeline._pack_latents(noise, *noise.shape).to(latent.dtype)

    @torch.inference_mode()
    def _capture(self, model, args, kwargs, output):
        if self._busy:
            return
        if args:
            raise ValueError("Expected keyword-only native FLUX prediction.")
        step, self._index = self._index, self._index + 1
        if step >= len(self.pipe.scheduler.timesteps):
            raise ValueError("Only one native prediction per step is supported.")
        inputs = model_kwargs(kwargs)
        latent = inputs["hidden_states"]
        expected = self.pipe.scheduler.timesteps[step].expand(1).to(latent.dtype) / 1000
        if latent.shape[0] != 1 or not torch.equal(inputs["timestep"], expected):
            raise ValueError("Unsupported batch or prediction schedule.")
        if step not in self.prediction_steps:
            return
        if not isinstance(output, tuple):
            raise ValueError("Expected return_dict=False in the native pipeline.")
        sigma = float(self.pipe.scheduler.sigmas[step])
        with self.auxiliary(latent):
            velocity, captured = native_prediction(model, inputs, self.initial_depth)
            center = latent.float() - sigma * velocity.float()
            image_stats, text_stats = Statistics(), Statistics()
            for index in range(self.candidates):
                seed = auxiliary_seed(
                    self.candidate_seed, self.seed, step, "flux-diversity-statistics", index
                )
                candidate = ((1 - sigma) * center + sigma * self.noise(latent, seed).float()).to(
                    latent.dtype
                )
                image, text, temb, rope = prefix(
                    model, model_kwargs(inputs, candidate), self.initial_depth
                )
                image_stats.update(image)
                text_stats.update(text)
            image = Moment(captured["image"], image_stats.variance())
            text = Moment(captured["text"], text_stats.variance())
            for index in range(self.initial_depth, self.sample_block + 1):
                image, text = propagate_block(
                    blocks(model)[index],
                    image,
                    text,
                    temb,
                    rope,
                    self.gains,
                    self.query_chunk,
                    self.reference,
                    single=index >= len(model.transformer_blocks),
                )
            variance = image.variance
            if not torch.isfinite(variance).all():
                raise FloatingPointError("Nonfinite propagated token variance.")
            noise_seed = (
                self.token_seed
                if step == self.prediction_steps[0]
                else auxiliary_seed(self.token_seed, step, 0, "flux-diversity-token")
            )
            generator = torch.Generator("cpu").manual_seed(noise_seed)
            epsilon = torch.randn(variance.shape, generator=generator, dtype=torch.float32).to(
                variance.device
            )
            delta = self.strength * variance.sqrt() * epsilon
            if not torch.isfinite(delta).all():
                raise FloatingPointError("Nonfinite token perturbation.")

            def inject(_module, _args, block_output):
                native_text, native_image = block_output
                if not torch.equal(native_image, image.mean) or not torch.equal(native_text, text.mean):
                    raise RuntimeError(
                        "The propagated token center differs from the native block output."
                    )
                return native_text, (native_image.float() + delta).to(native_image.dtype)

            handle = blocks(model)[self.sample_block].register_forward_hook(inject)
            try:
                return model(**inputs, return_dict=False)
            finally:
                handle.remove()
