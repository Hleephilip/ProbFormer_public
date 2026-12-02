import argparse
from pathlib import Path
from .pipeline import ProbFormer


def main():
    parser = argparse.ArgumentParser(description="Generate images with ProbFormer.")
    tasks = parser.add_subparsers(dest="task", required=True)
    for name in ("img-refine", "img-diversify"):
        task = tasks.add_parser(name)
        task.add_argument(
            "--checkpoint", required=True, help="Diffusers checkpoint directory or model ID."
        )
        task.add_argument("--prompt", required=True)
        task.add_argument("--seed", type=int, default=0)
        task.add_argument("--method", choices=("probformer", "base"), default="probformer")
        task.add_argument("--num-images", type=int)
        task.add_argument("--output-dir", type=Path, required=True)
        task.add_argument("--cpu-offload", action="store_true")
        task.add_argument("--local-files-only", action="store_true")
        if name == "img-refine":
            task.add_argument("--boundary-fraction", type=float, default=0.25)
            task.add_argument("--mask-fraction", type=float, default=0.4)
    args = parser.parse_args()
    generator = ProbFormer.from_pretrained(
        args.checkpoint,
        task=args.task,
        cpu_offload=args.cpu_offload,
        local_files_only=args.local_files_only,
    )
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
