import numpy as np
import pytest

from document_answers import answer
from document_answers.data import Question, balanced_sample, split
from document_answers.score import interval, outcome, overlap, summary
from document_answers.search import KeywordSearch, combine, found_rate, top


def question(i, article="a", answers=("x",)):
    return Question(str(i), f"question {i}", i, article, answers)


def test_keyword_search_prefers_the_passage_with_the_rare_word():
    search = KeywordSearch(["the cat sat on the mat", "the dog sat on the mat", "the bird sat on the fence"])
    assert top(search.scores(["where is the bird"]), 1)[0][0] == 2


def test_combined_search_rewards_agreement():
    a, b = np.array([[3.0, 2.0, 1.0]]), np.array([[0.0, 3.0, 1.0]])
    assert top(combine(a, b), 1)[0][0] == 1


def test_found_rate():
    scores = np.array([[0.9, 0.1, 0.5], [0.1, 0.2, 0.3]])
    assert found_rate(scores, [0, 0], 1) == 0.5
    assert found_rate(scores, [0, 0], 3) == 1


def test_tuning_and_test_articles_never_overlap():
    tuning, test = split([question(i, f"article {i % 35}") for i in range(350)])
    assert not {q.article for q in tuning} & {q.article for q in test}
    assert len({q.article for q in tuning}) == 10 and len(tuning) + len(test) == 350


def test_sample_is_half_unanswerable_and_repeatable():
    pool = [question(i, answers=("x",) if i % 3 else ()) for i in range(300)]
    sample = balanced_sample(pool, 100)
    assert sum(not q.answers for q in sample) == 50
    assert sample == balanced_sample(pool, 100)


@pytest.mark.parametrize(
    "reply, truths, expected",
    [
        ("The Rhine", ("Rhine",), "right"),
        ("the Danube", ("Rhine",), "wrong"),
        ("", ("Rhine",), "missed"),
        ("", (), "refused"),
        ("Rhine", (), "made_up"),
    ],
)
def test_outcomes(reply, truths, expected):
    assert outcome(reply, truths) == expected


def test_overlap_ignores_case_punctuation_and_articles():
    assert overlap("The 10th Century!", "10th century") == 1


def test_refusing_everything_is_only_half_correct():
    result = summary(["refused"] * 50 + ["missed"] * 50)
    assert result["correct"] == 0.5 and result["trust"] == 0


def test_interval_contains_the_share():
    low, high = interval([True] * 60 + [False] * 40)
    assert low < 0.6 < high


def test_checker_can_turn_an_answer_into_a_refusal(monkeypatch):
    def fake(system, user, schema):
        return {"supported": False} if system == answer.CHECK else {"answerable": True, "answer": "1066"}

    monkeypatch.setattr(answer, "ask", fake)
    assert answer.may_refuse("When?", ["text"]) == "1066"
    assert answer.refuse_and_check("When?", ["text"]) == ""


def test_broken_reply_counts_as_no_answer(monkeypatch):
    monkeypatch.setattr(answer, "ask", lambda *a: {})
    assert answer.always_answer("q", ["t"]) == "" and answer.may_refuse("q", ["t"]) == ""
