import argparse
from pathlib import Path
from .pipeline import ProbFormer


def main():
    parser = argparse.ArgumentParser(description="Generate images or videos with ProbFormer.")
    tasks = parser.add_subparsers(dest="task", required=True)
    for name in ("img-refine", "img-diversify", "video-refine"):
        task = tasks.add_parser(name)
        task.add_argument(
            "--checkpoint", required=True, help="Diffusers checkpoint directory or model ID."
        )
        task.add_argument("--prompt", required=True)
        task.add_argument("--seed", type=int, default=0)
        task.add_argument("--method", choices=("probformer", "base"), default="probformer")
        if name != "video-refine":
            task.add_argument("--num-images", type=int)
        task.add_argument("--output-dir", type=Path, required=True)
        if name == "video-refine":
            task.add_argument(
                "--attention-backend", choices=("reference", "tiled_tf32x3"), default="reference"
            )
        else:
            task.add_argument("--cpu-offload", action="store_true")
        task.add_argument("--local-files-only", action="store_true")
        if name in ("img-refine", "video-refine"):
            task.add_argument("--boundary-fraction", type=float, default=0.25)
            task.add_argument(
                "--mask-fraction", type=float, default=0.4 if name == "img-refine" else 0.2
            )
    args = parser.parse_args()
    generator = ProbFormer.from_pretrained(
        args.checkpoint,
        task=args.task,
        cpu_offload=getattr(args, "cpu_offload", False),
        local_files_only=args.local_files_only,
    )
    if args.task == "video-refine":
        from diffusers.utils import export_to_video

        frames = generator.generate(
            args.prompt,
            args.seed,
            method=args.method,
            boundary_fraction=args.boundary_fraction,
            mask_fraction=args.mask_fraction,
            attention_backend=args.attention_backend,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / f"{args.task}_{args.method}_{args.seed}.mp4"
        export_to_video(frames, str(path), fps=16)
        print(path)
        return
    images = generator.generate(
        args.prompt,
        args.seed,
        method=args.method,
        num_images=args.num_images,
        boundary_fraction=getattr(args, "boundary_fraction", None),
        mask_fraction=getattr(args, "mask_fraction", None),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed, image in enumerate(images, start=args.seed):
        path = args.output_dir / f"{args.task}_{args.method}_{seed}.png"
        image.save(path)
        print(path)


if __name__ == "__main__":
    main()
