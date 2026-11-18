"""Word-level explanations with WISH.

For each generated token, the caption so far is run through the model once more. At every layer the token's
logit-lens logit is differentiated with respect to that layer's attention probabilities at the predicting position,
which gives, for every head h, its attention row A_h and the gradient G_h over all keys.

Head score over the image cells j:
    C_hj = A_hj (G_hj - Gbar_h),   Gbar_h = sum_k A_hk G_hk over all keys k
    s_h  = sum_j [C_hj]_+ / (1 - sum_{j : C_hj > 0} A_hj)

The heads before the knee of the sorted positive scores are kept (at least three). Each kept head contributes its
positive image gradient, filtered by a 3x3 median, and the map is the weighted median across heads with linear rank
weights.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from .models import VLM, LayerCapture

DEFAULT_INSTRUCTION = "Write a one-sentence caption for this image:"
MIN_HEADS = 3
_FP16_MAX = torch.finfo(torch.float16).max


def wish_score(A_img: torch.Tensor, D_img: torch.Tensor) -> torch.Tensor:
    """Head scores [M] from the image attention A_img [M, N] and the centred image gradients D_img [M, N]."""
    C = A_img * D_img
    return C.clamp(min=0).sum(-1) / (1 - (A_img * (C > 0)).sum(-1)).clamp(min=1e-6)


def knee_select(score: torch.Tensor, min_heads: int = MIN_HEADS) -> torch.Tensor:
    """Indices of the heads before the knee of the sorted positive scores, highest score first.

    The knee is the point farthest below the chord from the largest to the smallest positive score. At least
    `min_heads` heads are returned.
    """
    pos = (score > 0).nonzero().flatten()
    if len(pos) < min_heads:
        return score.argsort(descending=True)[:min_heads]
    sv, order = score[pos].sort(descending=True)
    x = torch.linspace(0, 1, len(sv))
    y = (sv - sv[-1]) / (sv[0] - sv[-1]).clamp(min=1e-12)
    selected = pos[order[:int(((1 - x) - y).argmax()) + 1]]
    if len(selected) < min_heads:
        selected = pos[order[:min_heads]]
    return selected[score[selected].argsort(descending=True)]


def median3(P: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """3x3 median filter of every row of P [M, h * w], with replicate padding."""
    patches = F.unfold(F.pad(P.reshape(-1, 1, h, w), (1, 1, 1, 1), mode="replicate"), 3)
    return patches.median(1).values.reshape(P.shape)


def weighted_median(X: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Lower weighted median over dim 0 of X [n, N] with weights w [n]."""
    v, i = X.sort(0)
    cw = w[i].cumsum(0)
    j = (cw >= 0.5 * cw[-1:]).float().argmax(0)
    return v.gather(0, j[None])[0]


def wish_map(A: torch.Tensor, G: torch.Tensor, image_positions: torch.Tensor,
             grid: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The WISH map of one token.

    Args:
        A: attention rows of all heads over all keys, [M, S], with M = layers x heads.
        G: gradients of the token's logit with respect to A, [M, S].
        image_positions: positions of the image tokens in the sequence, [N].
        grid: image-token grid (h, w), with h * w = N.

    Returns:
        The map [h, w], the selected head indices ordered by score, and the scores of all heads [M].
    """
    h, w = grid
    gbar = (A * G).sum(-1, keepdim=True)
    A_img, G_img = A[:, image_positions], G[:, image_positions]
    score = wish_score(A_img, G_img - gbar)
    selected = knee_select(score)
    rank = torch.arange(1, len(selected) + 1, dtype=torch.float32)
    weights = (len(selected) + 1 - rank) / (len(selected) + 1 - rank).sum()
    m = weighted_median(median3(G_img[selected].clamp(min=0), h, w), weights)
    return m.reshape(h, w), selected, score


def normalize(m: torch.Tensor) -> torch.Tensor:
    """Min-max normalization to [0, 1]."""
    lo, hi = m.min(), m.max()
    return (m - lo) / (hi - lo) if hi > lo else torch.zeros_like(m)


@dataclass
class WishResult:
    """Caption and per-token WISH maps returned by `explain`.

    Attributes:
        caption: the generated caption.
        tokens: the generated tokens, decoded one by one.
        token_ids: the generated token ids.
        maps: [T, h, w] raw maps on the image-token grid; use `normalize` for display.
        heads: per token, the selected heads as flat indices layer * num_heads + head, highest score first.
        num_heads: attention heads per layer.
        grid: image-token grid (h, w).
        image: the image as given to the model (resized for fixed-resolution models).
        scores: per token, the scores of all heads (only with keep_scores=True).
    """

    caption: str
    tokens: List[str]
    token_ids: List[int]
    maps: torch.Tensor
    heads: List[torch.Tensor]
    num_heads: int
    grid: Tuple[int, int]
    image: Image.Image
    scores: Optional[List[torch.Tensor]] = field(default=None, repr=False)

    def head_names(self, t: int) -> List[str]:
        """Selected heads of token t as strings such as "L21H5"."""
        return [f"L{int(i) // self.num_heads}H{int(i) % self.num_heads}" for i in self.heads[t]]


def prepare_image(vlm: VLM, image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    size = vlm.arch.image_size
    return image.resize((size, size)) if size else image


def _as_fp16(x: torch.Tensor) -> torch.Tensor:
    return x.float().clamp(-_FP16_MAX, _FP16_MAX).half().float().cpu()


def explain(vlm: VLM, image: Image.Image, instruction: str = DEFAULT_INSTRUCTION, max_new_tokens: int = 64,
            keep_scores: bool = False) -> WishResult:
    """Caption `image` greedily and compute the WISH map of every generated token.

    Args:
        vlm: a model loaded with `VLM.from_pretrained`.
        image: the input image.
        instruction: the user prompt.
        max_new_tokens: maximum caption length in tokens.
        keep_scores: also return the scores of all heads for every token.
    """
    image = prepare_image(vlm, image)
    arch, tok = vlm.arch, vlm.tokenizer
    device = next(vlm.model.parameters()).device
    inputs = arch.build_inputs(image, arch.format_prompt(instruction)).to(device)
    input_ids = inputs["input_ids"]
    vision_kwargs = arch.vision_kwargs(inputs)
    image_positions = (input_ids[0] == arch.image_token_id).nonzero().flatten().cpu()
    if image_positions.numel() == 0:
        raise ValueError("the prompt contains no image tokens")
    grid = arch.grid_size(inputs, image_positions.numel())
    stop = arch.stop_token_ids()
    num_layers = len(vlm.layers)

    tokens, token_ids, maps, heads, scores = [], [], [], [], []
    num_heads = 0
    capture = LayerCapture(vlm.layers)
    try:
        for _ in range(max_new_tokens):
            capture.clear()
            vlm.model.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False,
                            **arch.step_kwargs(vision_kwargs, input_ids.shape[-1]))
            hidden = capture.hidden_states
            with torch.no_grad():
                nxt = vlm.lm_head(vlm.norm(hidden[num_layers - 1][:, -1])).argmax(-1)
            if int(nxt) in stop:
                break
            A_rows, G_rows = [], []
            for layer in range(num_layers):
                logit = vlm.lm_head(vlm.norm(hidden[layer][:, -1]))[0, nxt[0]]
                attn = capture.attentions[layer]
                (grad,) = torch.autograd.grad(logit, attn, retain_graph=layer < num_layers - 1)
                A_rows.append(_as_fp16(attn[0, :, -1, :].detach()))
                G_rows.append(_as_fp16(grad[0, :, -1, :]))
            num_heads = A_rows[0].shape[0]
            m, selected, s = wish_map(torch.cat(A_rows), torch.cat(G_rows), image_positions, grid)
            maps.append(m)
            heads.append(selected)
            if keep_scores:
                scores.append(s)
            tokens.append(tok.decode(nxt))
            token_ids.append(int(nxt))
            input_ids = torch.cat([input_ids, nxt[:, None]], dim=-1)
    finally:
        capture.clear()
        capture.remove()
    h, w = grid
    return WishResult(caption=tok.decode(token_ids), tokens=tokens, token_ids=token_ids,
                      maps=torch.stack(maps) if maps else torch.zeros(0, h, w), heads=heads, num_heads=num_heads,
                      grid=grid, image=image, scores=scores if keep_scores else None)
