"""Search, then answer."""

from .data import Passage, Question
from .search import KeywordSearch, MeaningSearch, combine, top

SHOWN = 5  # passages given to the model


def find(passages: list[Passage], questions: list[Question], n: int = SHOWN) -> list[list[int]]:
    texts = [f"{p.article}. {p.text}" for p in passages]
    asked = [q.text for q in questions]
    scores = combine(KeywordSearch(texts).scores(asked), MeaningSearch(texts).scores(asked))
    return top(scores, n).tolist()


def texts_for(passages: list[Passage], found: list[list[int]]) -> list[list[str]]:
    return [[passages[i].text for i in row] for row in found]
