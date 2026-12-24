"""LangGraph Q&A checkpoints really resume: real graph + real PostgresSaver, fake retrieval and LLM.

Scenario: the answer node crashes with a non-retryable error. The checkpoint written after
retrieve/gate must survive, and asking the SAME query again on the SAME thread must continue
from that checkpoint (retrieve not executed again) and finish the answer. Then conversation
memory, pruning and deletion are checked on the same thread.
"""

import json
import uuid
from types import SimpleNamespace

import psycopg
import pytest

from docqa import db
from docqa.config import settings
from docqa.qa import graph
from docqa.qa.retrieve import Hit


def _postgres_up() -> bool:
    try:
        psycopg.connect(settings.database_url, connect_timeout=2).close()
        return True
    except psycopg.OperationalError:
        return False


pytestmark = pytest.mark.skipif(not _postgres_up(), reason="Postgres not reachable")

TABLE = Hit(chunk_id=str(uuid.uuid4()), doc_id=str(uuid.uuid4()), doc_name="apple_10k.pdf", page_no=37,
            chunk_type="table", table_id=str(uuid.uuid4()), text="R&D row", bboxes=[], score=0.9,
            rerank_score=0.9, table_markdown="| (in millions) | 2022 | 2021 |\n|---|---|---|\n"
                                             "| Research and development | 26,251 | 21,914 |")


def good_json(year: str, value: str) -> str:
    return json.dumps({"refuse": False, "reason": "", "answer": f"R&D was ${value} million in {year} [C1].",
                       "claims": [{"text": f"R&D was ${value} million", "chunk_ids": ["C1"],
                                   "quote": f"Research and development | {value}"}]})


class FakeStream:
    """Stands in for ChatStream: yields deltas, then sets .result."""

    def __init__(self, text: str):
        self.text, self.result = text, None

    def __iter__(self):
        for i in range(0, len(self.text), 9):
            yield self.text[i:i + 9]
        self.result = SimpleNamespace(provider="fake", model="fake-1")


@pytest.fixture
def fakes(monkeypatch):
    """Counting fake retrieve, scripted fake chat_stream (an Exception item is raised), fake rewrite."""
    f = SimpleNamespace(searched=[], llm=[], rewrite_prompts=[], query_ids=[], thread=str(uuid.uuid4()))

    def fake_retrieve(q, doc_ids, strategy):
        f.searched.append(q)
        return [TABLE]

    def fake_chat_stream(*args, **kwargs):
        item = f.llm.pop(0)
        if isinstance(item, Exception):
            raise item
        return FakeStream(item)

    def fake_chat(messages, **kwargs):  # contextualize: rewrite the follow-up
        f.rewrite_prompts.append(messages[-1]["content"])
        return SimpleNamespace(text="What was Apple R&D in 2021?")

    monkeypatch.setattr(graph, "retrieve", fake_retrieve)
    monkeypatch.setattr(graph, "chat_stream", fake_chat_stream)
    monkeypatch.setattr(graph, "chat", fake_chat)
    db.init_schema()
    yield f
    graph.delete_thread(f.thread)
    db.execute("DELETE FROM queries WHERE id = ANY(%s::uuid[])", (f.query_ids,))


def new_query(f, question: str) -> str:
    qid = str(db.fetch_one("INSERT INTO queries (question) VALUES (%s) RETURNING id", (question,))["id"])
    f.query_ids.append(qid)
    return qid


def config(f) -> dict:
    return {"configurable": {"thread_id": f.thread}}


def test_crashed_answer_resumes_from_checkpoint_without_rerunning_retrieve(fakes):
    f = fakes
    q = "What was Apple R&D in 2022?"
    qid = new_query(f, q)
    f.llm.append(ValueError("simulated crash inside the answer node"))  # not LLMError: no node retry

    # Run 1 crashes inside `answer`.
    events = list(graph.answer_question(q, None, qid, thread_id=f.thread))
    assert events[-1]["event"] == "error" and "simulated crash" in events[-1]["data"]["message"]
    assert db.fetch_one("SELECT status FROM queries WHERE id = %s", (qid,))["status"] == "failed"
    assert f.searched == [q]

    # The checkpoint after retrieve + gate is in Postgres, and the thread is parked before `answer`.
    snap = graph._graph().get_state(config(f))
    assert snap.next == ("answer",)
    assert snap.values["query_id"] == qid and snap.values["hits"][0]["chunk_id"] == TABLE.chunk_id
    assert snap.tasks[0].name == "answer" and "simulated crash" in snap.tasks[0].error
    history = [s.next for s in graph._graph().get_state_history(config(f))]
    assert history[:4] == [("answer",), ("gate",), ("retrieve",), ("contextualize",)]  # newest first

    # Run 2: same query id + same thread -> resume. retrieve must NOT run again.
    f.llm.append(good_json("2022", "26,251"))
    events = list(graph.answer_question(q, None, qid, thread_id=f.thread))
    final = events[-1]
    assert final["event"] == "final", events
    assert final["data"]["answer"] == "R&D was $26,251 million in 2022 [1]." and not final["data"]["refused"]
    assert f.searched == [q]                                            # still one retrieval
    stages = [e["data"]["stage"] for e in events if e["event"] == "status"]
    assert "retrieving" not in stages and stages[0] == "answering"      # started at `answer`
    assert db.fetch_one("SELECT status FROM queries WHERE id = %s", (qid,))["status"] == "done"
    msgs = graph._graph().get_state(config(f)).values["messages"]
    assert [m.type for m in msgs] == ["human", "ai"]                    # question not duplicated
    assert graph._graph().get_state(config(f)).next == ()


def test_followup_prune_and_delete_on_same_thread(fakes):
    f = fakes
    f.llm.append(good_json("2022", "26,251"))
    q1 = "What was Apple R&D in 2022?"
    assert list(graph.answer_question(q1, None, new_query(f, q1), thread_id=f.thread))[-1]["event"] == "final"
    assert f.rewrite_prompts == []                       # first turn: nothing to rewrite

    # Follow-up: contextualize sees the previous question AND answer, retrieval gets the rewrite.
    f.llm.append(good_json("2021", "21,914"))
    events = list(graph.answer_question("and in 2021?", None, new_query(f, "and in 2021?"), thread_id=f.thread))
    assert events[-1]["data"]["answer"] == "R&D was $21,914 million in 2021 [1]."
    assert q1 in f.rewrite_prompts[-1] and "R&D was $26,251 million in 2022" in f.rewrite_prompts[-1]
    assert f.searched[-1] == "What was Apple R&D in 2021?"

    # prune keeps only the latest checkpoint of the thread; the conversation still continues.
    assert graph.prune_checkpoints() >= 1
    n = db.fetch_one("SELECT count(*) AS n FROM checkpoints WHERE thread_id = %s", (f.thread,))["n"]
    assert n == 1
    assert [m.type for m in graph._graph().get_state(config(f)).values["messages"]] == ["human", "ai"] * 2
    f.llm.append(good_json("2022", "26,251"))
    events = list(graph.answer_question("and 2022 again?", None, new_query(f, "and 2022 again?"),
                                        thread_id=f.thread))
    assert events[-1]["event"] == "final"
    assert "and in 2021?" in f.rewrite_prompts[-1]      # history survived the prune
    assert len(graph._graph().get_state(config(f)).values["messages"]) == 6

    # delete_thread forgets the conversation completely.
    graph.delete_thread(f.thread)
    assert graph._graph().get_state(config(f)).values == {}
    for table in ("checkpoints", "checkpoint_writes", "checkpoint_blobs"):
        assert db.fetch_one(f"SELECT count(*) AS n FROM {table} WHERE thread_id = %s", (f.thread,))["n"] == 0
