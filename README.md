# Document answers

[![tests](https://github.com/rhiray1996/document-answers/actions/workflows/tests.yml/badge.svg)](https://github.com/rhiray1996/document-answers/actions/workflows/tests.yml)

Can a language model say "I don't know" when a document does not hold the answer? This project
compares three ways of answering on 500 public questions, half of them with no answer.

**[Try it in your browser](https://rushikeshhiray.com/projects/document-answers)**

This is a personal project on public data. It uses no data or code from any employer.

## Main result

Letting the model refuse, then checking each answer against the text, raised correct replies from
43.4% to 77.0%. Answers the text did not support fell from 250 to 82.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/chart-dark.svg">
  <img src="docs/chart-light.svg" width="640" alt="Bar chart. Correct replies to 500 questions: always answers 43.4%, may refuse 60.2%, refuses and checks 77.0%.">
</picture>

## Results

500 test questions: 250 that their passage answers, and 250 that it does not.

| System | Right answer | Right to refuse | Not supported | Wrong | Missed | Correct overall (95% interval) |
|---|---|---|---|---|---|---|
| Always answers | 217 | 0 | 250 | 33 | 0 | 43.4% (39.2% to 47.6%) |
| May refuse | 219 | 82 | 168 | 28 | 3 | 60.2% (55.8% to 64.6%) |
| Refuses and checks | 217 | 168 | 82 | 23 | 10 | 77.0% (73.0% to 80.6%) |

For 95.2% of the questions that have an answer, the right passage was among the five the model saw.

## How it works

1. **Search.** BM25 keyword search and sentence embeddings each rank all 1,204 passages. The two
   rankings are combined with reciprocal rank fusion, and the best five passages are kept.
2. **Answer.** The model gives a short answer, or says the passages do not hold one.
3. **Check.** In a second call, the model decides if the passages directly support that answer.

## Run it

Tested with Python 3.14.

Install [Ollama](https://ollama.com) and get the model with `ollama pull qwen3:14b` (needs about
12 GB of GPU memory). Then:

```
pip install -r requirements.txt
python -m pytest -q                      # needs no model and no download
python -m document_answers.tune 200      # step 1: compare choices on 10 tuning articles
python -m document_answers.final         # step 2: final test on 25 other articles
```

The first run downloads the SQuAD 2.0 development set and checks that it is the exact file these
results came from. Model replies are saved in `cache/`, so a stopped run can continue.

## Limits

- "No answer" refers to the question's own passage. Some answers marked "not supported" are true.
- Answers are marked by word overlap with the accepted answers, so a correct answer in different
  words can be marked wrong.
- The passages are from Wikipedia, and the model may have seen them in training.

## Data

SQuAD 2.0: Rajpurkar, P., Jia, R. and Liang, P. (2018). Know What You Don't Know: Unanswerable
Questions for SQuAD. https://rajpurkar.github.io/SQuAD-explorer/. License: CC BY-SA 4.0. The examples
in `results/examples.json` come from it and carry the same license.

The code is under the MIT License. The full data is not included and keeps its own license.
