"""Text emotion analysis: a small, transparent lexicon-based classifier.

It handles negation ("not happy"), intensifiers ("very", "slightly"), emoji and
shouting (exclamation marks, ALL CAPS). It is deliberately simple and explainable:
the matched words are returned so the UI can show *why* a label was chosen.
"""
from __future__ import annotations

import re
from typing import Dict, List

from ..emotions import ModalityResult, normalize

# word -> (emotion, weight)
_LEX: Dict[str, tuple] = {}


def _add(emotion: str, weight: float, words: str) -> None:
    for w in words.split():
        _LEX.setdefault(w, (emotion, weight))


_add("happy", 2.0, "happy glad joy joyful delighted thrilled excited cheerful ecstatic overjoyed elated")
_add("happy", 1.5, "love loved loving great awesome wonderful amazing excellent fantastic brilliant perfect "
                   "proud grateful thankful blessed celebrate yay enjoy enjoyed smile laugh laughed beautiful")
_add("happy", 1.0, "good nice fun pleased best win won lucky hope")
_add("sad", 2.0, "sad unhappy depressed miserable heartbroken devastated hopeless grief sorrow lonely worthless")
_add("sad", 1.5, "cry cried crying tears hurt disappointed disappointing disappointment regret gloomy empty lost miss missed missing failure")
_add("sad", 1.0, "sorry down tired alone bad upset")
_add("angry", 2.0, "angry furious rage livid outraged enraged hate hated hatred")
_add("angry", 1.5, "mad annoyed irritated pissed hostile resent bitter frustrated frustrating annoying "
                   "unacceptable ridiculous stupid idiot")
_add("angry", 1.0, "damn hell fed argue")
_add("fear", 2.0, "afraid scared terrified frightened panic horror dread petrified")
_add("fear", 1.5, "fear anxious anxiety worried worry nervous threat danger paranoid terrifying")
_add("fear", 1.0, "stress stressed uneasy tense concerned")
_add("disgust", 2.0, "disgusting disgusted revolting repulsive vile nauseating appalling")
_add("disgust", 1.5, "gross nasty yuck eww filthy rotten sickening")
_add("disgust", 1.0, "awful horrible sick")
_add("surprise", 2.0, "astonished stunned speechless shocked unbelievable")
_add("surprise", 1.5, "surprised surprising wow whoa omg unexpected incredible sudden suddenly")
_add("surprise", 1.0, "unexpectedly")

_EMOJI = {
    "😀": ("happy", 2), "😃": ("happy", 2), "😄": ("happy", 2), "😊": ("happy", 2), "😁": ("happy", 2),
    "🙂": ("happy", 1), "😍": ("happy", 2), "🥰": ("happy", 2), "😂": ("happy", 2), "🤣": ("happy", 2),
    "😢": ("sad", 2), "😭": ("sad", 2), "😞": ("sad", 2), "😔": ("sad", 2), "☹": ("sad", 2),
    "😠": ("angry", 2), "😡": ("angry", 2), "🤬": ("angry", 2),
    "😨": ("fear", 2), "😱": ("fear", 2), "😰": ("fear", 2),
    "🤢": ("disgust", 2), "🤮": ("disgust", 2),
    "😮": ("surprise", 2), "😲": ("surprise", 2), "🤯": ("surprise", 2),
}

_NEGATORS = {"not", "no", "never", "without", "cannot", "cant", "dont", "doesnt", "didnt", "isnt",
             "wasnt", "arent", "wont", "hardly", "neither"}
_BOOSTERS = {"very": 1.5, "really": 1.4, "extremely": 1.8, "so": 1.4, "totally": 1.5, "absolutely": 1.7,
             "incredibly": 1.7, "completely": 1.6, "utterly": 1.7, "deeply": 1.5}
_DAMPERS = {"slightly": 0.5, "kinda": 0.6, "somewhat": 0.6, "little": 0.6, "bit": 0.6, "barely": 0.4}
_TOKEN = re.compile(r"[a-z']+")


def _lookup(token: str):
    if token in _LEX:
        return _LEX[token]
    for suffix in ("ing", "ed", "ly", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)]
            for cand in (stem, stem + "e"):
                if cand in _LEX:
                    return _LEX[cand]
    return None


def analyze_text(text: str) -> ModalityResult:
    text = text.strip()
    scores: Dict[str, float] = {}
    matched: List[Dict] = []

    clean = text.replace("’", "'").lower()
    tokens = [t.replace("'", "") for t in _TOKEN.findall(clean)]

    for i, tok in enumerate(tokens):
        hit = _lookup(tok)
        if not hit:
            continue
        emotion, weight = hit
        window = tokens[max(0, i - 3):i]
        mult = 1.0
        for w in window:
            mult *= _BOOSTERS.get(w, _DAMPERS.get(w, 1.0))
        weight *= mult
        if any(w in _NEGATORS for w in window):
            # "not happy" reads as mildly sad; "not angry" reads as calm/slightly positive.
            if emotion == "happy":
                emotion, weight = "sad", weight * 0.6
            else:
                emotion, weight = "happy", weight * 0.3
            matched.append({"word": tok, "emotion": emotion, "weight": round(weight, 2), "negated": True})
        else:
            matched.append({"word": tok, "emotion": emotion, "weight": round(weight, 2)})
        scores[emotion] = scores.get(emotion, 0.0) + weight

    for ch in text:
        if ch in _EMOJI:
            emotion, weight = _EMOJI[ch]
            scores[emotion] = scores.get(emotion, 0.0) + weight
            matched.append({"word": ch, "emotion": emotion, "weight": float(weight)})

    evidence = sum(scores.values())
    # Shouting: exclamation marks and ALL-CAPS words amplify whatever emotion is present.
    shout = 1 + 0.1 * min(text.count("!"), 3) + (0.15 if re.search(r"\b[A-Z]{3,}\b", text) else 0.0)
    scores = {k: v * shout for k, v in scores.items()}
    evidence *= shout

    scores["neutral"] = 1.0  # baseline: no evidence -> neutral
    probs = normalize(scores)
    confidence = 0.3 if evidence == 0 else min(0.95, evidence / (evidence + 1.5))
    return ModalityResult(
        modality="text", probs=probs, confidence=confidence,
        details={"matched": matched[:20], "words": len(tokens)},
    )
