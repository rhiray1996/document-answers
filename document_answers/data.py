"""Download, check and split the SQuAD 2.0 development set."""

import hashlib
import json
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SHA256 = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
PATH = Path(__file__).parents[1] / "data" / "dev-v2.0.json"
SEED = 7
TUNING_ARTICLES = 10


@dataclass(frozen=True)
class Passage:
    id: int
    article: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    passage: int  # the passage the question was written about
    article: str
    answers: tuple[str, ...]  # empty when the passage does not hold the answer


def download(path: Path = PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Unexpected file contents: {digest}")
    return path


def load() -> tuple[list[Passage], list[Question]]:
    passages, questions = [], []
    for article in json.loads(download().read_text(encoding="utf-8"))["data"]:
        title = article["title"].replace("_", " ")
        for paragraph in article["paragraphs"]:
            passage = Passage(len(passages), title, paragraph["context"].strip())
            passages.append(passage)
            for q in paragraph["qas"]:
                answers = () if q["is_impossible"] else tuple(sorted({a["text"] for a in q["answers"]}))
                questions.append(Question(q["id"], q["question"].strip(), passage.id, title, answers))
    return passages, questions


def split(questions: list[Question]) -> tuple[list[Question], list[Question]]:
    """Split by article, so nothing about a test article is seen while choosing settings."""
    articles = sorted({q.article for q in questions})
    random.Random(SEED).shuffle(articles)
    tuning = set(articles[:TUNING_ARTICLES])
    return [q for q in questions if q.article in tuning], [q for q in questions if q.article not in tuning]


def balanced_sample(questions: list[Question], size: int) -> list[Question]:
    """Half answerable, half not, chosen at random."""
    rng = random.Random(SEED)
    yes = rng.sample([q for q in questions if q.answers], size // 2)
    no = rng.sample([q for q in questions if not q.answers], size // 2)
    mixed = yes + no
    rng.shuffle(mixed)
    return mixed
