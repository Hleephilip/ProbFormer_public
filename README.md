# ProbFormer: Probabilistic Transformers for Generative Models

[Hyunsoo Lee](http://hleephilip.github.io/) · [Jihwan Kim](http://jjihwan.github.io/) · [Sanghyeok Chu](https://sanghyeokchu.github.io/) · [Jin Young Choi](https://scholar.google.com/citations?user=LRCLJfwAAAAJ&hl=en) · [Sungsu Hur](https://scholar.google.com/citations?user=pjRhvEYAAAAJ&hl=en) · [Bohyung Han](https://cv.snu.ac.kr/index.php/~bhhan/)

ProbFormer models uncertainty in the tokens of a pretrained generative Transformer. It estimates channel-wise variance at an intermediate block and propagates it alongside the native token features. SD3 image refinement uses this signal to select patches for correction. FLUX image diversification uses it to sample intermediate image tokens.

## Installation

Use Python 3.10 and a CUDA-enabled installation of PyTorch. From this repository, run:

```bash
python -m pip install .
probformer --help
```

Generation was tested on one NVIDIA RTX A6000 (48 GB) with Python 3.10, PyTorch 2.11.0+cu128, Diffusers 0.35.2, Transformers 4.57.3, and Accelerate 1.15.0. The four commands below were validated with local checkpoints and without CPU offload. The checkpoints must include the complete Diffusers pipeline, including text encoders and the VAE. Obtain access through the model pages for [Stable Diffusion 3 Medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium) and [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev). Set `SD3_CHECKPOINT` and `FLUX_CHECKPOINT` below to your checkpoint directories. You can also pass a Hugging Face model ID to `--checkpoint`. Add `--local-files-only` for offline use.

## Image refinement

```bash
probformer img-refine --checkpoint "$SD3_CHECKPOINT" --prompt "Octagon-shaped Jupiter" --seed 0 --output-dir outputs/sd3_ours
probformer img-refine --checkpoint "$SD3_CHECKPOINT" --prompt "Octagon-shaped Jupiter" --seed 0 --method base --output-dir outputs/sd3_base
```

Both commands produce one 1024 × 1024 image using 28 steps and guidance scale 7. ProbFormer uses four candidates, initializes uncertainty after block 6, selects the top 40% of patches, and applies one correction after each of the first three scheduler updates. For the WHOOPS! configuration, add `--boundary-fraction 0.1 --mask-fraction 0.2`.

## Image diversification

```bash
probformer img-diversify --checkpoint "$FLUX_CHECKPOINT" --prompt "a photo of a refrigerator" --seed 0 --output-dir outputs/flux_ours
probformer img-diversify --checkpoint "$FLUX_CHECKPOINT" --prompt "a photo of a refrigerator" --seed 0 --method base --output-dir outputs/flux_base
```

Each command generates eight 512 × 512 images sequentially from seeds 0 through 7, using 28 steps and guidance scale 3.5. Use `--num-images 1` for a single sample. ProbFormer uses four candidates to initialize uncertainty after block 5 and samples image tokens after block 29 during sampling steps 2–4 with strength 15. Block and step numbers here start at 1.

Both tasks accept `--cpu-offload` to move inactive pipeline components to host memory. PNG filenames include the task, method, and seed. Running the same configuration in the same output directory replaces the corresponding files.

## Python API

```python
import os
from probformer import ProbFormer

model = ProbFormer.from_pretrained(os.environ["FLUX_CHECKPOINT"], task="img-diversify")
images = model.generate("a photo of a refrigerator", seed=0, num_images=2)
images[0].save("blue_tv.png")
```

## Acknowledgments

We thank the authors of the following projects for releasing their code and models.

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)
- [Transformers](https://github.com/huggingface/transformers)
- [PyTorch](https://github.com/pytorch/pytorch)
- [Stability AI](https://huggingface.co/stabilityai/stable-diffusion-3-medium)
- [Black Forest Labs](https://github.com/black-forest-labs/flux)

The ProbFormer code is released under the [MIT License](LICENSE). An upstream [MIT copyright notice](licenses/importance-token-merge-MIT.txt) is included for the FLUX moment implementation. Model weights are distributed by their respective authors under the terms listed on the model pages.
