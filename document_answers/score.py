"""Turn answers into the four outcomes that matter to a person using the system."""

import re
from collections import Counter

import numpy as np

OUTCOMES = ["right", "wrong", "missed", "refused", "made_up"]


def tokens(text: str) -> list[str]:
    """Same cleaning as the official SQuAD score: lower case, no punctuation, no articles."""
    text = re.sub(r"[^\w\s]", "", text.lower())
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def overlap(answer: str, truth: str) -> float:
    """F1 of shared words."""
    a, t = tokens(answer), tokens(truth)
    same = sum((Counter(a) & Counter(t)).values())
    return 2 * same / (len(a) + len(t)) if same else 0.0


def outcome(answer: str, truths: tuple[str, ...]) -> str:
    """
    right     answered correctly (at least half overlap with an accepted answer)
    wrong     the answer was there, but the reply is something else
    missed    the answer was there, but the system said "I don't know"
    refused   the answer was not there, and the system said so
    made_up   the answer was not there, but the system gave one anyway
    """
    if not truths:
        return "made_up" if answer else "refused"
    if not answer:
        return "missed"
    return "right" if max(overlap(answer, t) for t in truths) >= 0.5 else "wrong"


def interval(hits: list[bool], repeats: int = 2000, seed: int = 0) -> list[float]:
    """95% bootstrap interval for a share."""
    values = np.asarray(hits, float)
    picks = np.random.default_rng(seed).integers(0, len(values), (repeats, len(values)))
    return [float(v) for v in np.percentile(values[picks].mean(axis=1), [2.5, 97.5])]


def summary(outcomes: list[str]) -> dict:
    good = [o in ("right", "refused") for o in outcomes]
    given = [o for o in outcomes if o in ("right", "wrong", "made_up")]
    trust = [o == "right" for o in given]
    return {
        "counts": {name: outcomes.count(name) for name in OUTCOMES},
        "correct": float(np.mean(good)),
        "correct_interval": interval(good),
        "trust": float(np.mean(trust)) if trust else 0.0,
        "trust_interval": interval(trust) if trust else [0.0, 0.0],
    }
