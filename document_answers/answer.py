"""Answer from the passages, refuse when they do not hold the answer, and check the answer."""

import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "qwen3:14b"
SERVER = "http://localhost:11434/api/chat"
CACHE = Path(__file__).parents[1] / "cache"

ALWAYS = """Answer the question using the passages.
Reply with the shortest exact phrase from the passages that answers it. Always give an answer."""

MAY_REFUSE = """Answer the question using only the passages.
Reply with the shortest exact phrase from the passages that answers it.
Some questions cannot be answered from the passages, even when a passage looks related. If the passages do not state the answer, set "answerable" to false and leave "answer" empty."""

CHECK = """You check answers against sources. Read the passages, the question and the proposed answer.
Look closely at names, dates, negations and what exactly is being asked. A question may change one detail so that the passages no longer answer it.
Set "supported" to true only if the passages directly state that this is the answer to this exact question."""

ANSWER = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
ANSWER_OR_REFUSE = {
    "type": "object",
    "properties": {"answerable": {"type": "boolean"}, "answer": {"type": "string"}},
    "required": ["answerable", "answer"],
}
VERDICT = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "supported": {"type": "boolean"}},
    "required": ["reason", "supported"],
}


def ask(system: str, user: str, schema: dict) -> dict:
    """One call to the local model. Replies are saved, so a run can stop and continue."""
    body = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "format": schema,
        "options": {"temperature": 0, "seed": 7, "num_ctx": 4096, "num_predict": 200},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    data = json.dumps(body, sort_keys=True).encode()
    saved = CACHE / f"{hashlib.sha256(data).hexdigest()[:32]}.json"
    if saved.exists():
        return json.loads(saved.read_text(encoding="utf-8"))
    request = urllib.request.Request(SERVER, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        text = json.load(response)["message"]["content"]
    try:
        reply = json.loads(text)
    except json.JSONDecodeError:  # cut off at the length limit
        reply = {}
    CACHE.mkdir(exist_ok=True)
    saved.write_text(json.dumps(reply), encoding="utf-8")
    return reply


def context(passages: list[str]) -> str:
    return "\n\n".join(f"Passage {i}: {p}" for i, p in enumerate(passages, 1))


def always_answer(question: str, passages: list[str]) -> str:
    return ask(ALWAYS, f"{context(passages)}\n\nQuestion: {question}", ANSWER).get("answer", "").strip()


def may_refuse(question: str, passages: list[str]) -> str:
    """Empty text means "I don't know"."""
    reply = ask(MAY_REFUSE, f"{context(passages)}\n\nQuestion: {question}", ANSWER_OR_REFUSE)
    return reply.get("answer", "").strip() if reply.get("answerable") else ""


def refuse_and_check(question: str, passages: list[str]) -> str:
    """Answer first, then ask the model to check that answer in a separate call."""
    answer = may_refuse(question, passages)
    if not answer:
        return ""
    user = f"{context(passages)}\n\nQuestion: {question}\nProposed answer: {answer}"
    return answer if ask(CHECK, user, VERDICT).get("supported") else ""


SYSTEMS = {"always": always_answer, "refuse": may_refuse, "check": refuse_and_check}


def run(system: str, questions: list[str], passages: list[list[str]], workers: int = 4) -> list[str]:
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(SYSTEMS[system], questions, passages))
