"""Step 2. Run the final test on articles that played no part in tuning, and save the results."""

import json
import random
from pathlib import Path

from .answer import MODEL, SYSTEMS, run
from .data import SEED, balanced_sample, load, split
from .pipeline import SHOWN, find, texts_for
from .score import interval, outcome, summary

OUT = Path(__file__).parents[1] / "results"
SIZE = 500
EXAMPLES = 60


def main() -> dict:
    passages, questions = load()
    test = split(questions)[1]
    sample = balanced_sample(test, SIZE)
    found = find(passages, sample)
    texts = texts_for(passages, found)

    answers, outcomes = {}, {}
    for system in SYSTEMS:
        answers[system] = run(system, [q.text for q in sample], texts)
        outcomes[system] = [outcome(a, q.answers) for a, q in zip(answers[system], sample)]
        print(system, summary(outcomes[system]), flush=True)

    own = [q.passage in row for q, row in zip(sample, found) if q.answers]
    result = {
        "model": MODEL,
        "passages": len(passages),
        "shown": SHOWN,
        "questions": SIZE,
        "articles": len({q.article for q in test}),
        "passage_found": sum(own) / len(own),
        "passage_found_interval": interval(own),
        "systems": {name: summary(o) for name, o in outcomes.items()},
    }
    # Examples are picked at random, not by hand.
    picked = random.Random(SEED).sample(range(SIZE), EXAMPLES)
    examples = [
        {
            "question": sample[i].text,
            "article": sample[i].article,
            "passage": passages[sample[i].passage].text,
            "found": sample[i].passage in found[i],
            "truth": list(sample[i].answers),
            "replies": {name: {"answer": answers[name][i], "outcome": outcomes[name][i]} for name in SYSTEMS},
        }
        for i in picked
    ]
    result = json.loads(json.dumps(result), parse_float=lambda v: round(float(v), 4))
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (OUT / "examples.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
