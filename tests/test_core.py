import pytest
import torch

from wish import SUPPORTED_MODELS, knee_select, median3, normalize, weighted_median, wish_map, wish_score
from wish.models import FAMILIES, _family


def test_wish_score_matches_definition():
    A = torch.tensor([[0.2, 0.3, 0.1]])
    D = torch.tensor([[1.0, -2.0, 0.5]])
    expected = (0.2 * 1.0 + 0.1 * 0.5) / (1 - (0.2 + 0.1))
    assert torch.allclose(wish_score(A, D), torch.tensor([expected]))


def test_knee_select_keeps_heads_before_the_knee():
    score = torch.tensor([5.0, 4.0, 0.1, 0.05, -1.0, 0.02])
    assert knee_select(score).tolist() == [0, 1, 2]


def test_knee_select_returns_at_least_min_heads():
    score = torch.tensor([10.0, 0.01, 0.01, 0.01, 0.01])
    assert len(knee_select(score)) == 3
    assert len(knee_select(torch.tensor([1.0, -1.0, -2.0, -3.0]))) == 3


def test_knee_select_orders_by_score():
    score = torch.tensor([0.1, 3.0, 0.2, 2.0, 0.05, 0.01])
    selected = knee_select(score)
    assert score[selected].tolist() == sorted(score[selected].tolist(), reverse=True)


def test_weighted_median():
    X = torch.tensor([[1.0], [2.0], [3.0]])
    assert weighted_median(X, torch.tensor([1.0, 1.0, 1.0])).item() == 2.0
    assert weighted_median(X, torch.tensor([0.0, 0.0, 1.0])).item() == 3.0
    assert weighted_median(X, torch.tensor([3.0, 1.0, 1.0])).item() == 1.0


def test_median3_removes_isolated_peak():
    P = torch.zeros(1, 25)
    P[0, 12] = 1.0
    assert median3(P, 5, 5).abs().sum().item() == 0.0
    flat = torch.full((2, 12), 0.5)
    assert torch.equal(median3(flat, 3, 4), flat)


def test_wish_map_shapes():
    torch.manual_seed(0)
    heads, seq, h, w = 12, 30, 4, 5
    A = torch.softmax(torch.randn(heads, seq), -1)
    G = torch.randn(heads, seq)
    positions = torch.arange(5, 5 + h * w)
    m, selected, score = wish_map(A, G, positions, (h, w))
    assert m.shape == (h, w)
    assert score.shape == (heads,)
    assert len(selected) >= 3
    assert (m >= 0).all()


def test_normalize():
    m = torch.tensor([[1.0, 3.0], [2.0, 5.0]])
    n = normalize(m)
    assert n.min().item() == 0.0 and n.max().item() == 1.0
    assert torch.equal(normalize(torch.ones(2, 2)), torch.zeros(2, 2))


@pytest.mark.parametrize("model_id", list(SUPPORTED_MODELS))
def test_supported_models_have_a_known_family(model_id):
    assert SUPPORTED_MODELS[model_id].family in FAMILIES


def test_family_detection():
    assert _family("llava", ["LlavaForConditionalGeneration"]) == "llava"
    assert _family("qwen3_vl", ["Qwen3VLForConditionalGeneration"]) == "qwen3_vl"
    assert _family("", ["LLaVAOneVision1_5_ForConditionalGeneration"]) == "onevision"
    assert _family("glm4v", ["Glm4vForConditionalGeneration"]) == "glm4v"
    assert _family("mllama", ["MllamaForConditionalGeneration"]) is None
