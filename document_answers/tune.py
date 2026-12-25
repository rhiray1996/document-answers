"""Step 1. Compare search methods and answering systems on the tuning articles only."""

import sys
import time
from collections import Counter

from .answer import SYSTEMS, run
from .data import balanced_sample, load, split
from .pipeline import find, texts_for
from .score import outcome, summary


def main(size: int) -> None:
    passages, questions = load()
    sample = balanced_sample(split(questions)[0], size)
    texts = texts_for(passages, find(passages, sample))
    for system in SYSTEMS:
        start = time.time()
        answers = run(system, [q.text for q in sample], texts)
        got = [outcome(a, q.answers) for a, q in zip(answers, sample)]
        s = summary(got)
        print(f"{system:<8}{time.time() - start:6.0f}s  correct {s['correct']:.3f}  trust {s['trust']:.3f}  {dict(Counter(got))}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
