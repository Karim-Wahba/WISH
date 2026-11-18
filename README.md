<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/title_dark.png">
  <img src="assets/title_light.png" alt="WISH: Word-Informed Selection of Heads for Vision-Language Explainability" width="760">
</picture>

[Karim Wahba](https://karim-wahba.github.io/)<sup>1</sup>, [Madhav Iyengar](https://madhavesdios.github.io/)<sup>1</sup>, [Walid Bousselham](https://walidbousselham.com/)<sup>2</sup>, [Hilde Kuehne](https://hildekuehne.github.io/)<sup>1</sup>

<sup>1</sup>University of Tübingen &nbsp;&nbsp; <sup>2</sup>Google DeepMind

[![arXiv](https://img.shields.io/badge/arXiv-2611.35931-b31b1b.svg)](https://arxiv.org/abs/2611.35931)
[![Project Page](https://img.shields.io/badge/Project-Page-1f72b8.svg)](https://karim-wahba.github.io/wish/)
[![PDF](https://img.shields.io/badge/Paper-PDF-555555.svg)](https://arxiv.org/pdf/2611.35931)
[![PyPI](https://img.shields.io/pypi/v/wish-vlm.svg)](https://pypi.org/project/wish-vlm/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/Karim-Wahba/WISH/blob/main/LICENSE)

</div>

**TL;DR** WISH explains each word a vision-language model generates. It ranks every attention head by how much
blocking the head's view of the image would lower the word's logit, keeps the top heads and builds the heatmap from
them only.

## News

- **[2026-12]** v1.0.0: code and the `wish-vlm` package released, with support for six vision-language models.
- **[2026-11-26]** Paper released on [arXiv](https://arxiv.org/abs/2611.35931), together with the
  [project page](https://karim-wahba.github.io/wish/) and its interactive map explorer.

## Method

For every generated word, WISH works in four steps over all attention heads of all layers.

1. **Head ranking.** The word's logit at each layer is differentiated with respect to that layer's attention
   probabilities. From a head's attention row *A* and its gradient *G*, WISH estimates how much blocking the head's
   attention to the image would lower the logit:
   *C<sub>j</sub> = A<sub>j</sub> (G<sub>j</sub> − Ḡ)* over the image tokens *j*, with *Ḡ* the attention-weighted mean
   gradient, and the score *s = Σ<sub>j</sub> [C<sub>j</sub>]<sub>+</sub> / (1 − Σ<sub>j: C<sub>j</sub>>0</sub> A<sub>j</sub>)*.
2. **Adaptive head selection.** The heads are sorted by score and the heads before the knee of the curve are kept, at
   least three. The number of heads therefore changes from word to word.
3. **Per-head spatial filtering.** Each selected head gives a map from its positive gradient over the image tokens,
   cleaned by a 3 × 3 median filter.
4. **Cross-head aggregation.** The final map is the weighted median of the head maps, with weights that decrease
   linearly with the head's rank.

<p align="center"><img src="assets/method.gif" alt="The four steps of WISH for the word sheep, LLaVA-1.5" width="100%"></p>

## Examples

<p align="center"><img src="assets/qualitative.png" alt="Visual explanations of object words: WISH, TAM and DEX-AR" width="100%"></p>

Visual explanations of object words in the models' own captions, comparing WISH, TAM and DEX-AR. Explained words are
underlined and bold. More examples, with the map of every word of each caption, are in the explorer on the
[project page](https://karim-wahba.github.io/wish/).

## Installation

```bash
pip install wish-vlm            # the library
pip install "wish-vlm[demo]"    # the library and the wish-demo command
```

GLM-4.6V-Flash and LLaVA-OneVision-2 need transformers 5, the other models were tested with transformers 4.57. For a
reproducible setup, install the tested versions from source:

```bash
git clone https://github.com/Karim-Wahba/WISH.git
cd WISH
conda create -n wish python=3.10 -y
conda activate wish
pip install -r requirements.txt        # or requirements-tf5.txt for GLM-4.6V-Flash and LLaVA-OneVision-2
pip install -e ".[demo]"
```

A GPU with 40 GB of memory runs every supported model. BakLLaVA peaks at about 28 GB and Qwen3-VL-8B at about 22 GB.

## Demo

```bash
wish-demo                         # BakLLaVA on the bundled example image, writes wish_heatmaps.png
wish-demo --all-words             # the map of every word of the caption
wish-demo --model Qwen/Qwen3-VL-8B-Instruct --image my.jpg --words A,dog,a,cat --out dog_cat.png
wish-demo --list-models           # the tested checkpoints
```

The model captions the image greedily with the prompt "Write a one-sentence caption for this image:". The figure shows
the maps of the words given with `--words`, matched in caption order, and the caption as title with those words in
bold.

<p align="center"><img src="assets/demo_output.png" alt="Output of wish-demo with BakLLaVA" width="100%"></p>

## Usage

```python
from PIL import Image
from wish import VLM, explain, normalize

vlm = VLM.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
result = explain(vlm, Image.open("my_image.jpg"))

print(result.caption)
for t, token in enumerate(result.tokens):
    heatmap = normalize(result.maps[t])   # [h, w] on the image-token grid, values in [0, 1]
    heads = result.head_names(t)          # selected heads, for example ["L21H5", "L18H30", ...]
```

`explain` takes an optional `instruction` (the prompt), `max_new_tokens` and `keep_scores`, which also returns the
score of every head for every token. `result.image` is the image as the model saw it, so the maps can be resized to
it directly.

## Supported models

| Model | Hugging Face checkpoint | Released | Input resolution | transformers | Since |
|---|---|---|---|---|---|
| LLaVA-1.5-7B | [`llava-hf/llava-1.5-7b-hf`](https://huggingface.co/llava-hf/llava-1.5-7b-hf) | Dec 2023 | 336 × 336 | 4.57 | v1.0.0 |
| BakLLaVA-1 | [`llava-hf/bakLlava-v1-hf`](https://huggingface.co/llava-hf/bakLlava-v1-hf) | Dec 2023 | 336 × 336 | 4.57 | v1.0.0 |
| LLaVA-OneVision-1.5-8B | [`lmms-lab/LLaVA-OneVision-1.5-8B-Instruct`](https://huggingface.co/lmms-lab/LLaVA-OneVision-1.5-8B-Instruct) | Sep 2025 | native | 4.57 | v1.0.0 |
| Qwen3-VL-8B | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Oct 2025 | native | 4.57 | v1.0.0 |
| GLM-4.6V-Flash | [`zai-org/GLM-4.6V-Flash`](https://huggingface.co/zai-org/GLM-4.6V-Flash) | Dec 2025 | native | 5 | v1.0.0 |
| LLaVA-OneVision-2-8B | [`lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct`](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct) | May 2026 | native | 5 | v1.0.0 |

Release dates are those of the Hugging Face checkpoints. LLaVA-1.5 and BakLLaVA images are resized to 336 × 336, so
the map covers the whole image. The other models keep the image's own resolution. New models are added in minor
releases, listed in the [changelog](https://github.com/Karim-Wahba/WISH/blob/main/CHANGELOG.md).

> [!NOTE]
> Only the checkpoints above are tested. Other checkpoints of the same architecture families (LLaVA-1.5, Qwen3-VL,
> LLaVA-OneVision and GLM-4V), for example other sizes, load and should work the same way, but their maps have not
> been validated, and `VLM.from_pretrained` warns when it loads one. Models with other architectures are not supported
> and raise an error.

## Citation

If you find WISH useful, please cite:

```bibtex
@article{wahba2026wish,
  title         = {{WISH}: Word-Informed Selection of Heads for Vision-Language Explainability},
  author        = {Wahba, Karim and Iyengar, Madhav and Bousselham, Walid and Kuehne, Hilde},
  journal       = {arXiv preprint arXiv:2611.35931},
  year          = {2026},
  eprint        = {2611.35931},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.35931}
}
```

## License

The code is released under the [MIT License](https://github.com/Karim-Wahba/WISH/blob/main/LICENSE). The model weights keep the licenses of their
own checkpoints. The example image is from the PASCAL VOC 2012 dataset (image 2009_000219).
