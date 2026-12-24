"""Q&A graph helpers: refusal gate, streamed answer extraction, JSON parsing, citation renumbering."""

from docqa.qa.graph import answer_prefix, gate, parse_json, renumber, strip_think


def hit(cid: str, rerank_score=None) -> dict:
    return {"chunk_id": cid, "doc_id": "d1", "doc_name": "a.pdf", "page_no": 3, "chunk_type": "table",
            "table_id": "t1", "text": f"text of {cid}", "bboxes": [{"page_no": 3, "x0": 0, "y0": 0, "x1": 1, "y1": 1}],
            "rerank_score": rerank_score}


def test_gate():
    assert gate([]) is not None                                  # no evidence: refuse without the LLM
    assert gate([hit("a", 0.01)]) is None                        # weak evidence: the LLM decides


def test_answer_prefix_streams_only_the_answer_field():
    assert answer_prefix('{"refuse": false, "reason": "", "ans') == ""
    assert answer_prefix('{"refuse": false, "answer": "Revenue was \\"$5') == 'Revenue was "$5'
    assert answer_prefix('{"answer": "line\\') == "line"                  # incomplete escape held back
    assert answer_prefix('{"answer": "caf\\u00e9 [C1]", "claims": [') == "café [C1]"


def test_parse_json_tolerates_fences():
    assert parse_json('```json\n{"refuse": true}\n```') == {"refuse": True}
    assert parse_json("not json") is None
    assert parse_json("[1, 2]") is None
    assert parse_json('<think>maybe {"x": 1}</think>Sure: {"refuse": false}') == {"refuse": False}


def test_strip_think_handles_open_block_while_streaming():
    assert strip_think('<think>a</think>{"answer": "b"') == '{"answer": "b"'
    assert strip_think('{"answer": "b"} <think>still thinking') == '{"answer": "b"} '


def test_renumber_in_order_of_first_appearance():
    by_label = {"C1": hit("x"), "C4": hit("y"), "C7": hit("z")}
    text, citations = renumber("A [C7]. B [C1, C7]. C [C4][C1]. D [C9].", by_label)
    assert text == "A [1]. B [2][1]. C [3][2]. D ."   # unknown C9 dropped (verify blocks it earlier)
    assert [(c["n"], c["chunk_id"]) for c in citations] == [(1, "z"), (2, "x"), (3, "y")]
    assert citations[0]["kind"] == "table" and citations[0]["page_no"] == 3 and citations[0]["table_id"] == "t1"


# ---------- end-to-end over the real Postgres checkpointer (fake retrieval + fake LLM) ----------

import json  # noqa: E402
import uuid  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import psycopg  # noqa: E402
import pytest  # noqa: E402

from docqa.config import settings  # noqa: E402
from docqa.qa import graph  # noqa: E402
from docqa.qa.retrieve import Hit  # noqa: E402


def _postgres_up() -> bool:
    try:
        psycopg.connect(settings.database_url, connect_timeout=2).close()
        return True
    except psycopg.OperationalError:
        return False


class FakeStream:
    """Stands in for docqa.llm.client.ChatStream: yields deltas, then exposes .result."""

    def __init__(self, text: str):
        self.text, self.result = text, None

    def __iter__(self):
        for i in range(0, len(self.text), 7):
            yield self.text[i:i + 7]
        self.result = SimpleNamespace(provider="fake", model="fake-1")


CREATED: list[str] = []  # queries rows made by the test, deleted at its end


def _new_query(question: str) -> str:
    from docqa import db
    db.init_schema()
    CREATED.append(str(db.fetch_one("INSERT INTO queries (question) VALUES (%s) RETURNING id", (question,))["id"]))
    return CREATED[-1]


@pytest.mark.skipif(not _postgres_up(), reason="Postgres not reachable")
def test_graph_end_to_end_with_followup_retry_and_gate(monkeypatch):
    from docqa import db

    table = Hit(chunk_id=str(uuid.uuid4()), doc_id=str(uuid.uuid4()), doc_name="apple_10k.pdf", page_no=37,
                chunk_type="table", table_id=str(uuid.uuid4()), text="R&D row", bboxes=[], score=0.9,
                rerank_score=0.9, table_markdown="| (in millions) | 2022 | 2021 |\n|---|---|---|\n"
                                                 "| Research and development | 26,251 | 21,914 |")
    good = {"refuse": False, "reason": "", "answer": "R&D was $26,251 million in 2022 [C1].",
            "claims": [{"text": "R&D was $26,251 million", "chunk_ids": ["C1"],
                        "quote": "Research and development | 26,251"}]}
    bad = {**good, "answer": "R&D was $99 million [C1]."}
    llm_outputs: list[str] = []
    searched: list[str] = []
    monkeypatch.setattr(graph, "retrieve", lambda q, d, s: searched.append(q) or [table])
    monkeypatch.setattr(graph, "chat_stream", lambda *a, **k: FakeStream(llm_outputs.pop(0)))
    monkeypatch.setattr(graph, "chat", lambda *a, **k: SimpleNamespace(text="What was Apple R&D in 2021?"))

    # Turn 1: answer streams, verifies, citations are renumbered, queries row is filled in.
    thread = str(uuid.uuid4())
    llm_outputs.append("```json\n" + json.dumps(good) + "\n```")
    q1 = _new_query("What was Apple R&D in 2022?")
    events = list(graph.answer_question("What was Apple R&D in 2022?", None, q1, thread_id=thread))
    kinds = [e["event"] for e in events]
    assert kinds[0] == "status" and "token" in kinds and kinds[-1] == "final"
    assert "".join(e["data"]["text"] for e in events if e["event"] == "token") == good["answer"]
    final = events[-1]["data"]
    assert final["answer"] == "R&D was $26,251 million in 2022 [1]." and not final["refused"]
    assert final["citations"][0]["chunk_id"] == table.chunk_id and final["thread_id"] == thread
    row = db.fetch_one("SELECT status, refused, citations, strategy FROM queries WHERE id = %s", (q1,))
    assert row["status"] == "done" and not row["refused"] and row["citations"][0]["n"] == 1

    # Turn 2 (same thread): follow-up is rewritten from history; bad answer twice -> refuse.
    llm_outputs += [json.dumps(bad), json.dumps(bad)]
    q2 = _new_query("and in 2021?")
    events = list(graph.answer_question("and in 2021?", None, q2, thread_id=thread))
    assert searched[-1] == "What was Apple R&D in 2021?"
    assert {"stage": "retrying"} in [e["data"] for e in events if e["event"] == "status"]
    final = events[-1]["data"]
    assert final["refused"] and "$99 million" in final["reason"] and final["citations"] == []
    messages = graph._graph().get_state({"configurable": {"thread_id": thread}}).values["messages"]
    assert [m.type for m in messages] == ["human", "ai", "human", "ai"]

    # Stored history is capped; pruning keeps the conversation; delete_thread forgets it.
    monkeypatch.setattr(graph, "MAX_STORED_MESSAGES", 3)
    llm_outputs.append(json.dumps(good))
    list(graph.answer_question("and in 2022?", None, _new_query("and in 2022?"), thread_id=thread))
    config = {"configurable": {"thread_id": thread}}
    assert len(graph._graph().get_state(config).values["messages"]) == 3
    assert graph.prune_checkpoints() >= 1
    assert db.fetch_one("SELECT count(*) AS n FROM checkpoints WHERE thread_id = %s", (thread,))["n"] == 1
    assert len(graph._graph().get_state(config).values["messages"]) == 3
    graph.delete_thread(thread)
    assert graph._graph().get_state(config).values == {}

    # Gate: no evidence at all refuses without calling the LLM (llm_outputs is empty: a call would fail).
    monkeypatch.setattr(graph, "retrieve", lambda q, d, s: [])
    q3 = _new_query("What is the CEO's favourite colour?")
    final = list(graph.answer_question("What is the CEO's favourite colour?", None, q3))[-1]["data"]
    assert final["refused"] and "No relevant evidence" in final["reason"]
    db.execute("DELETE FROM queries WHERE id = ANY(%s::uuid[])", (CREATED,))
