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

ProbFormer models uncertainty in the tokens of a pretrained generative Transformer. It estimates token variance at an intermediate transformer block and propagates it alongside the native token features. Image and video refinement uses this signal to select tokens for correction. Image diversification uses it to sample intermediate image tokens.


## Installation

### Image environment

The image refinement and diversification examples were tested on an NVIDIA RTX A6000. Use a dedicated Python 3.10 environment with CUDA-enabled PyTorch. From this repository:

```bash
python3.10 -m venv .venv/image
source .venv/image/bin/activate
# Install CUDA-enabled PyTorch for your system, then install the image package.
python -m pip install .
```

### Video environment

Video refinement was tested on a single NVIDIA B200. Use a dedicated Python 3.10 environment on Linux with PyTorch 2.11.0 (CUDA 12.8) and Triton 3.6.0. Run the following commands from the repository root.

```bash
python3.10 -m venv .venv/video
source .venv/video/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c requirements/video.txt ".[video]"
```

## Command-line examples

Run `probformer --help` in either environment to list the commands.

### Image refinement

Set `SD3_CHECKPOINT` to a Diffusers checkpoint directory or the model ID `stabilityai/stable-diffusion-3-medium-diffusers`.

```bash
source .venv/image/bin/activate
export SD3_CHECKPOINT="/path/to/stable-diffusion-3-medium-diffusers"
probformer img-refine --checkpoint "$SD3_CHECKPOINT" --prompt "Cylinder-shaped Mercury" --seed 0 --output-dir outputs/sd3_ours
probformer img-refine --checkpoint "$SD3_CHECKPOINT" --prompt "Cylinder-shaped Mercury" --seed 0 --method base --output-dir outputs/sd3_base
```

Both commands produce one 1024 × 1024 image.

### Image diversification

Set `FLUX_CHECKPOINT` to a Diffusers checkpoint directory or the model ID `black-forest-labs/FLUX.1-dev`.

```bash
source .venv/image/bin/activate
export FLUX_CHECKPOINT="/path/to/FLUX.1-dev"
probformer img-diversify --checkpoint "$FLUX_CHECKPOINT" --prompt "a photo of a refrigerator" --seed 0 --output-dir outputs/flux_ours
probformer img-diversify --checkpoint "$FLUX_CHECKPOINT" --prompt "a photo of a refrigerator" --seed 0 --method base --output-dir outputs/flux_base
```

Each command generates eight 512 × 512 images sequentially from seeds 0 through 7.

### Video refinement

Set `WAN_CHECKPOINT` to a Diffusers checkpoint directory or model ID. Choose `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` or `Wan-AI/Wan2.2-T2V-A14B-Diffusers`. 

```bash
source .venv/video/bin/activate
export WAN_CHECKPOINT="/path/to/Wan2.2-T2V-A14B-Diffusers"
prompt="A pristine snowbank collapses, triggering a small avalanche where clumps of snow break apart into powder as they slide."
probformer video-refine --checkpoint "$WAN_CHECKPOINT" --prompt "$prompt" --output-dir outputs/wan_refine
probformer video-refine --checkpoint "$WAN_CHECKPOINT" --prompt "$prompt" --method base --output-dir outputs/wan_base
```

Both commands generate one 832 × 480 video with 81 frames at 16 FPS.


## Python API

### Image example

```python
import os
from probformer import ProbFormer

model = ProbFormer.from_pretrained(os.environ["FLUX_CHECKPOINT"], task="img-diversify")
prompt = "a photo of a refrigerator"
images = model.generate(prompt, seed=0, num_images=2)
images[0].save("refrigerator.png")
```

### Video example

```python
import os
from diffusers.utils import export_to_video
from probformer import ProbFormer

model = ProbFormer.from_pretrained(os.environ["WAN_CHECKPOINT"], task="video-refine")
prompt = "A pristine snowbank collapses, triggering a small avalanche where clumps of snow break apart into powder as they slide."
frames = model.generate(prompt, seed=0)
export_to_video(frames, "snowbank.mp4", fps=16)
```

## Acknowledgments

We thank the authors of the following projects for releasing their code and models.

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)
- [Transformers](https://github.com/huggingface/transformers)
- [PyTorch](https://github.com/pytorch/pytorch)
- [Stability AI](https://huggingface.co/stabilityai/stable-diffusion-3-medium)
- Wan Team ([Wan2.1](https://github.com/Wan-Video/Wan2.1) and [Wan2.2](https://github.com/Wan-Video/Wan2.2))
- [Black Forest Labs](https://github.com/black-forest-labs/flux)

The ProbFormer code is released under the [MIT License](LICENSE). 


## Citation

```bibtex
@article{lee2026probabilistic,
  title={Probabilistic Transformers for Generative Models},
  author={Lee, Hyunsoo and Kim, Jihwan and Chu, Sanghyeok and Choi, Jin Young and Hur, Sungsu and Han, Bohyung},
  journal={arXiv:2612.05810},
  year={2026}
}
```