# ProbFormer: Probabilistic Transformers for Generative Models

[Hyunsoo Lee](http://hleephilip.github.io/) · [Jihwan Kim](http://jjihwan.github.io/) · [Sanghyeok Chu](https://sanghyeokchu.github.io/) · [Jin Young Choi](https://scholar.google.com/citations?user=LRCLJfwAAAAJ&hl=en) · [Sungsu Hur](https://scholar.google.com/citations?user=pjRhvEYAAAAJ&hl=en) · [Bohyung Han](https://cv.snu.ac.kr/index.php/~bhhan/)

ProbFormer models uncertainty in the tokens of a pretrained generative Transformer. It estimates token variance at an intermediate block and propagates it alongside the native token features. Image refinement uses this signal to select patches for correction. Image diversification uses it to sample intermediate image tokens.

## Installation

Use Python 3.10 and a CUDA-enabled installation of PyTorch. From this repository, run:

```bash
python -m pip install .
probformer --help
```

## Image refinement

```bash
probformer img-refine --checkpoint "$SD3_CHECKPOINT" --prompt "Octagon-shaped Jupiter" --seed 0 --output-dir outputs/sd3_ours
probformer img-refine --checkpoint "$SD3_CHECKPOINT" --prompt "Octagon-shaped Jupiter" --seed 0 --method base --output-dir outputs/sd3_base
```

Both commands produce one 1024 × 1024 image.

## Image diversification

```bash
probformer img-diversify --checkpoint "$FLUX_CHECKPOINT" --prompt "a photo of a refrigerator" --seed 0 --output-dir outputs/flux_ours
probformer img-diversify --checkpoint "$FLUX_CHECKPOINT" --prompt "a photo of a refrigerator" --seed 0 --method base --output-dir outputs/flux_base
```

Each command generates eight 512 × 512 images sequentially from seeds 0 through 7.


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
