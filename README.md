<h1 align="center">ProbFormer: Probabilistic Transformers for Generative Models</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.05810"><img src="https://img.shields.io/badge/arXiv-2612.05810-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv"></a>
  <a href="https://hleephilip.github.io/ProbFormer/"><img src="https://img.shields.io/badge/Project-Website-2563EB?style=for-the-badge" alt="Project Website"></a>
</p>

<p align="center">
  <a href="http://hleephilip.github.io/">Hyunsoo Lee</a> · <a href="http://jjihwan.github.io/">Jihwan Kim</a> · <a href="https://sanghyeokchu.github.io/">Sanghyeok Chu</a> · <a href="https://scholar.google.com/citations?user=LRCLJfwAAAAJ&amp;hl=en">Jin Young Choi</a> · <a href="https://scholar.google.com/citations?user=pjRhvEYAAAAJ&amp;hl=en">Sungsu Hur</a> · <a href="https://cv.snu.ac.kr/index.php/~bhhan/">Bohyung Han</a>
</p>


<p align="center">
  <img src="assets/ProbFormer_teaser.gif" alt="ProbFormer teaser" width="800">
</p>

ProbFormer models uncertainty in the tokens of a pretrained generative Transformer. It estimates token variance at an intermediate transformer block and propagates it alongside the native token features. Image refinement uses this signal to select tokens for correction. Image diversification uses it to sample intermediate image tokens.


## Installation

Use Python 3.10 and a CUDA-enabled installation of PyTorch. From this repository, run:

```bash
python -m pip install .
probformer --help
```

## Image refinement

```bash
probformer img-refine --checkpoint "$SD3_CHECKPOINT" --prompt "Cylinder-shaped Mercury" --seed 0 --output-dir outputs/sd3_ours
probformer img-refine --checkpoint "$SD3_CHECKPOINT" --prompt "Cylinder-shaped Mercury" --seed 0 --method base --output-dir outputs/sd3_base
```

Both commands produce one 1024 × 1024 image

## Image diversification

```bash
probformer img-diversify --checkpoint "$FLUX_CHECKPOINT" --prompt "a photo of a refrigerator" --seed 0 --output-dir outputs/flux_ours
probformer img-diversify --checkpoint "$FLUX_CHECKPOINT" --prompt "a photo of a refrigerator" --seed 0 --method base --output-dir outputs/flux_base
```

Each command generates eight 512 × 512 images sequentially from seeds 0 through 7.

## Video refinement

Coming soon!

## Python API

```python
import os
from probformer import ProbFormer

model = ProbFormer.from_pretrained(os.environ["FLUX_CHECKPOINT"], task="img-diversify")
images = model.generate("a photo of a refrigerator", seed=0, num_images=2)
images[0].save("refrigerator.png")
```

## Acknowledgments

We thank the authors of the following projects for releasing their code and models.

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)
- [Transformers](https://github.com/huggingface/transformers)
- [PyTorch](https://github.com/pytorch/pytorch)
- [Stability AI](https://huggingface.co/stabilityai/stable-diffusion-3-medium)
- [Black Forest Labs](https://github.com/black-forest-labs/flux)

The ProbFormer code is released under the [MIT License](LICENSE). 
