import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("cv2")

from wish.demo import bold_caption, pick  # noqa: E402

WORDS = [["A", 0], ["woman", 1], ["with", 2], ["a", 3], ["camera", 4], ["and", 5], ["a", 6], ["cow.", 7]]


def test_pick_matches_in_caption_order():
    assert pick(WORDS, ["A", "woman", "camera", "a", "cow"]) == [0, 1, 4, 6, 7]


def test_pick_stops_at_missing_word():
    assert pick(WORDS, ["woman", "dog", "cow"]) == [1]


def test_bold_caption_escapes_special_characters():
    words = [["50%", 0], ["snake_case", 1], ["$5", 2]]
    text = bold_caption(words, {0, 1, 2})
    assert text == r"$\bf{50}$% $\bf{snake}$_$\bf{case}$ \$$\bf{5}$"
