from contextlib import nullcontext
import torch
from diffusers import FluxPipeline, StableDiffusion3Pipeline
from .applications.img_refine import ImageRefinement
from .applications.img_diversify import ImageDiversification


class ProbFormer:
    """Single-GPU generation using the native sampler or a ProbFormer intervention."""

    def __init__(self, pipeline, task):
        self.pipeline = pipeline
        self.task = task

    @classmethod
    def from_pretrained(cls, checkpoint, *, task, cpu_offload=False, local_files_only=False):
        if task == "video-refine":
            from .applications.video_refine import VideoRefinement

            if cpu_offload:
                raise ValueError("video-refine requires a single CUDA GPU with resident denoisers.")
            return VideoRefinement.from_pretrained(checkpoint, local_files_only=local_files_only)
        models = {"img-refine": StableDiffusion3Pipeline, "img-diversify": FluxPipeline}
        if task not in models:
            raise ValueError(f"Unknown generation task: {task}")
        pipeline = models[task].from_pretrained(
            checkpoint, torch_dtype=torch.bfloat16, local_files_only=local_files_only
        )
        if cpu_offload:
            pipeline.enable_model_cpu_offload()
        else:
            pipeline.to("cuda")
        return cls(pipeline, task)

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        seed,
        *,
        method="probformer",
        num_images=None,
        boundary_fraction=None,
        mask_fraction=None,
    ):
        """Generate PIL images in ascending seed order."""
        refinement = self.task == "img-refine"
        if method not in ("base", "probformer"):
            raise ValueError("method must be base or probformer")
        if not refinement and (boundary_fraction is not None or mask_fraction is not None):
            raise ValueError("Refinement fractions apply only to img-refine.")
        boundary = 0.25 if boundary_fraction is None else boundary_fraction
        fraction = 0.4 if mask_fraction is None else mask_fraction
        if not 0 <= boundary < 1 or not 0 < fraction <= 1:
            raise ValueError("Expected boundary in [0, 1) and mask fraction in (0, 1].")
        count = (1 if refinement else 8) if num_images is None else num_images
        if count < 1:
            raise ValueError("num_images must be positive")
        images = []
        for image_seed in range(seed, seed + count):
            options = {}
            intervention = nullcontext()
            if method == "probformer":
                if refinement:
                    options.update(
                        callback_on_step_end=ImageRefinement(image_seed, boundary, fraction),
                        callback_on_step_end_tensor_inputs=[
                            "latents",
                            "prompt_embeds",
                            "pooled_prompt_embeds",
                        ],
                    )
                else:
                    intervention = ImageDiversification(self.pipeline, image_seed)
            with intervention:
                result = self.pipeline(
                    prompt=prompt,
                    height=1024 if refinement else 512,
                    width=1024 if refinement else 512,
                    num_inference_steps=28,
                    max_sequence_length=256 if refinement else 512,
                    guidance_scale=7 if refinement else 3.5,
                    generator=torch.Generator("cpu").manual_seed(image_seed),
                    **options,
                )
            images.append(result.images[0])
        return images
