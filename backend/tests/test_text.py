import pytest

from app.analyzers.text import analyze_text
from app.emotions import top


def label(text):
    return top(analyze_text(text).probs)[0]


@pytest.mark.parametrize("text,expected", [
    ("I am so happy and excited about this wonderful news!", "happy"),
    ("I feel lonely and hopeless, I just want to cry", "sad"),
    ("This is unacceptable, I am furious and I hate it", "angry"),
    ("I'm terrified and anxious about tomorrow", "fear"),
    ("That is disgusting, absolutely revolting", "disgust"),
    ("Wow, I am shocked, that was totally unexpected", "surprise"),
    ("The meeting is at three o'clock in room four", "neutral"),
    ("😭😢", "sad"),
    ("😡", "angry"),
])
def test_basic_emotions(text, expected):
    assert label(text) == expected


def test_negation_flips_polarity():
    assert label("I am happy") == "happy"
    assert label("I am not happy") != "happy"
    assert label("I am not angry at all") != "angry"


def test_intensifier_and_dampener_change_strength():
    strong = analyze_text("I am extremely happy").probs["happy"]
    plain = analyze_text("I am happy").probs["happy"]
    weak = analyze_text("I am slightly happy").probs["happy"]
    assert strong > plain > weak


def test_shouting_amplifies():
    assert analyze_text("I am angry!!!").probs["angry"] > analyze_text("I am angry").probs["angry"]


def test_no_evidence_is_neutral_with_low_confidence():
    r = analyze_text("table chair window")
    assert top(r.probs)[0] == "neutral" and r.confidence <= 0.3 + 1e-9


def test_probabilities_are_valid_and_matches_are_explained():
    r = analyze_text("I love this but I am worried")
    assert pytest.approx(sum(r.probs.values())) == 1.0
    words = {m["word"] for m in r.details["matched"]}
    assert {"love", "worried"} <= words


def test_simple_stemming():
    assert label("I was crying and feeling hurt") == "sad"


def test_negated_and_inflected_words_together():
    r = analyze_text("I am not happy, this is really disappointing")
    assert top(r.probs)[0] == "sad"
    assert {"happy", "disappointing"} <= {m["word"] for m in r.details["matched"]}
