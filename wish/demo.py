"""Caption an image and plot the WISH heatmaps of chosen words of the caption.

    wish-demo
    wish-demo --all-words
    wish-demo --model Qwen/Qwen3-VL-8B-Instruct --image my.jpg --words A,dog,a,cat --out heatmaps.png
    wish-demo --list-models

Words given with --words are matched in caption order and case-sensitively, so "A,woman,camera,a,cow" picks the "a"
that follows "camera". Maps are min-max normalized and overlaid on the image.
"""
import argparse
import os
import re

try:
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.cm as cm
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as err:
    raise ImportError("the demo needs the demo extras: pip install 'wish-vlm[demo]'") from err
from PIL import Image

from .core import DEFAULT_INSTRUCTION, explain, normalize
from .models import SUPPORTED_MODELS, VLM

DEFAULT_IMAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "voc_2009_000219.jpg")
MODEL_NAMES = {"llava-hf/llava-1.5-7b-hf": "LLaVA-1.5", "llava-hf/bakLlava-v1-hf": "BakLLaVA",
               "Qwen/Qwen3-VL-8B-Instruct": "Qwen3-VL", "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct": "LLaVA-OV-1.5",
               "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct": "LLaVA-OV-2", "zai-org/GLM-4.6V-Flash": "GLM-4.6V"}
PUNCT = ".,;:!?\"'"
WORD_CHARS = re.compile(r"[^\W_]+")


def words_of(tokenizer, token_ids):
    """The caption's words as [text, index of the word's first token].

    Each token's text is taken as the growth of the decoded prefix, which keeps the leading spaces that some
    tokenizers drop when a single token is decoded.
    """
    out, prev = [], ""
    for t in range(len(token_ids)):
        cur = tokenizer.decode(token_ids[:t + 1], skip_special_tokens=True)
        s, prev = cur[len(prev):], cur
        if s[:1].isspace() or not out:
            out.append([s.strip(), t])
        else:
            out[-1][0] += s
    return [w for w in out if w[0]]


def pick(words, wanted):
    """Indices into `words` of the wanted words, matched in order, case-sensitive and ignoring punctuation."""
    idx, i = [], 0
    for n, w in enumerate(wanted):
        while i < len(words) and words[i][0].strip(PUNCT) != w:
            i += 1
        if i == len(words):
            missing = ", ".join(repr(x) for x in wanted[n:])
            print(f"not found in caption order: {missing}")
            break
        idx.append(i)
        i += 1
    return idx


def _bold(text):
    return WORD_CHARS.sub(lambda m: r"$\bf{" + m.group() + "}$", text)


def bold_caption(words, shown):
    """The caption with the shown words in bold."""
    parts = []
    for i, (raw, _) in enumerate(words):
        raw = raw.replace("$", r"\$")
        parts.append(_bold(raw) if i in shown else raw)
    return " ".join(parts)


def overlay(image, m):
    im = np.asarray(image).astype(np.float32)
    H, W = im.shape[:2]
    m = cv2.resize(normalize(m).numpy().astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    return (0.5 * im + 0.5 * cm.jet(m)[..., :3] * 255).clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="llava-hf/bakLlava-v1-hf", help="Hugging Face id or local path")
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--prompt", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--words", default="A,woman,camera,a,cow",
                    help="comma-separated words of the caption to show, in caption order")
    ap.add_argument("--all-words", action="store_true", help="show every word of the caption")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="wish_heatmaps.png")
    ap.add_argument("--list-models", action="store_true", help="print the tested checkpoints and exit")
    args = ap.parse_args()
    if args.list_models:
        for model_id, info in SUPPORTED_MODELS.items():
            print(f"{model_id:50s} {info.name:24s} transformers {info.transformers}")
        return

    vlm = VLM.from_pretrained(args.model, device=args.device)
    image = Image.open(args.image).convert("RGB")
    res = explain(vlm, image, args.prompt, args.max_new_tokens)
    print("caption:", res.caption.strip())
    if not res.token_ids:
        print("the model generated an empty caption")
        return

    words = words_of(vlm.tokenizer, res.token_ids)
    content = [i for i, (w, _) in enumerate(words) if any(c.isalnum() for c in w)]
    shown = content if args.all_words else pick(words, [w.strip() for w in args.words.split(",") if w.strip()])
    if not shown:
        print("none of --words is in the caption; showing every word")
        shown = content

    panels = [None] + shown
    nc = min(6, len(panels))
    nr = -(-len(panels) // nc)
    W, H = image.size
    cell = 2.8
    fig, axes = plt.subplots(nr, nc, figsize=(cell * nc, nr * (cell * H / W + 0.45) + 0.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, panels):
        if i is None:
            ax.imshow(image)
            ax.set_title("image", fontsize=12)
        else:
            w, t = words[i]
            ax.imshow(overlay(image, res.maps[t]))
            ax.set_title(f'"{w.strip(PUNCT)}"', fontsize=12, parse_math=False)
    name = MODEL_NAMES.get(args.model, args.model.rstrip("/").split("/")[-1])
    fig.suptitle(f"{name}: {bold_caption(words, set(shown))}", fontsize=13)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
