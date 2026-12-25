r"""Q&A flow as a LangGraph state machine with Postgres checkpoints.

    contextualize -> retrieve -> gate --(no/weak evidence, no LLM call)----------------> finish
                                   \-> answer -> verify --(ok)--> finalize ------------> finish
                                         ^         |--(failed, first try)--> answer (failures listed)
                                         |         |--(failed again)--> refuse ------> finish
                                         |         \--(model refused)----------------> finish
                                         \-- QuotaExhausted (refused) -----------------> finish

- Conversation memory: the checkpoint thread is the conversation (`thread_id`, default the
  query id). `messages` accumulates every question and final answer through `add_messages`;
  `contextualize` rewrites a follow-up ("and in 2021?") into a standalone question from the
  last few turns before retrieval.
- Durability: every finished node is checkpointed in Postgres; a crashed run of the same query
  resumes from its last finished node. Transient errors are retried by node RetryPolicy.

answer_question() runs the graph for one question and yields SSE event dicts:
    {"event": "status" | "token" | "final" | "error", "data": {...}}
"""

import json
import re
import time
from collections.abc import Iterator
from dataclasses import asdict
from functools import cache
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import RetryPolicy
from psycopg.types.json import Jsonb

from docqa import db
from docqa.config import settings
from docqa.llm.client import LLMError, QuotaExhausted, chat, chat_stream
from docqa.qa.prompts import build_messages, evidence_text, labels, retry_message
from docqa.qa.retrieve import Hit, retrieve
from docqa.qa.verify import LABEL_RE, cited_labels, normalize_label, render_answer, verify

MAX_ATTEMPTS = 2       # first answer + one retry after failed verification
HISTORY_MESSAGES = 6   # last 3 question/answer turns are used to rewrite a follow-up
MAX_STORED_MESSAGES = 20  # older turns are removed from the checkpointed conversation
SNIPPET_CHARS = 300

REWRITE_SYSTEM = (
    "Rewrite the user's last question as one standalone search question, using the conversation "
    "only to resolve references (it, they, that year, the same metric, ...). Keep company names, "
    "years and metrics explicit. If it is already standalone, return it unchanged. "
    "Return only the question.")


class QAState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # whole conversation, kept across runs
    question: str             # as typed by the user
    search_query: str         # standalone version used for retrieval and the answer prompt
    doc_ids: list[str] | None
    query_id: str
    strategy: str
    hits: list[dict]          # asdict(Hit), best first
    retrieval_ms: int
    raw: str                  # last raw model output (sent back on retry)
    draft: dict               # parsed model JSON
    failures: list[str]
    attempts: int
    refused: bool
    reason: str
    answer: str               # final text with [n] markers
    citations: list[dict]
    provider: str
    model: str


def _event(name: str, **data) -> dict:
    return {"event": name, "data": data}


# ---------- pure helpers (unit-tested) ----------

def strip_think(text: str) -> str:
    """Drop <think>...</think> reasoning (some free models emit it), including an unclosed one."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.split("<think>")[0]


def gate(hits: list[dict]) -> str | None:
    """Refusal reason when retrieval found nothing at all, else None.
    Whether weak evidence answers the question is the LLM's call (it may refuse), not a score threshold."""
    if not hits:
        return "No relevant evidence was found in the selected documents."
    return None


def answer_prefix(buffer: str) -> str:
    """Decoded value of the "answer" string inside a partial JSON stream, for draft tokens."""
    m = re.search(r'"answer"\s*:\s*"', buffer)
    if not m:
        return ""
    raw, i = [], m.end()
    while i < len(buffer):
        ch = buffer[i]
        if ch == "\\":
            size = 6 if buffer[i + 1:i + 2] == "u" else 2   # \uXXXX or \n, \" ...
            if i + size > len(buffer):
                break                                      # escape not complete yet
            raw.append(buffer[i:i + size])
            i += size
            continue
        if ch == '"':
            break                                          # end of the answer string
        raw.append(ch)
        i += 1
    try:
        return json.loads('"' + "".join(raw) + '"', strict=False)
    except ValueError:
        return ""


def parse_json(text: str) -> dict | None:
    """Parse the model output; tolerate <think> blocks, code fences, text around the JSON object and
    raw newlines inside strings (bulleted answers)."""
    text = strip_think(text)
    try:
        value = json.loads(text, strict=False)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(text[start:end + 1], strict=False)
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


def renumber(answer: str, hits_by_label: dict[str, dict]) -> tuple[str, list[dict]]:
    """Replace [C7][C2] markers with [1][2] in order of first appearance and build citations
    from the chunk payloads (never from model text)."""
    order = [lbl for lbl in cited_labels(answer) if lbl in hits_by_label]
    number = {lbl: n for n, lbl in enumerate(order, 1)}

    def sub(m: re.Match) -> str:
        parts = [normalize_label(p) for p in re.split(r"[,;]", m.group(1))]
        return "".join(f"[{number[p]}]" for p in parts if p in number)

    citations = []
    for lbl in order:
        h = hits_by_label[lbl]
        citations.append({
            "n": number[lbl], "chunk_id": h["chunk_id"], "doc_id": h["doc_id"], "doc_name": h["doc_name"],
            "page_no": h["page_no"], "bboxes": h["bboxes"], "kind": h["chunk_type"],
            "table_id": h["table_id"], "snippet": h["text"][:SNIPPET_CHARS],
        })
    return re.sub(r"(\[\d+\])(?:\1)+", r"\1", LABEL_RE.sub(sub, answer)), citations


def quota_reason(exc: Exception) -> str:
    when = getattr(exc, "resume_after", None)  # datetime set by docqa.llm.client.QuotaExhausted
    return f"LLM quota exhausted, retry after {when.isoformat(timespec='minutes') if when else 'the provider limits reset'}"


def _evidence(hits: list[dict]) -> dict[str, str]:
    """Label -> text used by verify(): what the model saw, plus doc/page/section for years etc."""
    out = {}
    for lbl, h in zip(labels(hits), hits):
        hit = Hit(**h)
        out[lbl] = f"{hit.doc_name} page {hit.page_no} {hit.heading_path or ''}\n{evidence_text(hit)}"
    return out


# ---------- graph nodes ----------

def contextualize_node(state: QAState) -> QAState:
    """Rewrite a follow-up into a standalone question using the last few turns (one cheap LLM call)."""
    get_stream_writer()(_event("status", stage="retrieving"))
    history = state["messages"][:-1][-HISTORY_MESSAGES:]  # the last message is the current question
    if not history or (len(state["question"].split()) >= 10 and not re.search(
            r"\b(it|they|them|their|its|those|that|same|previous|above|again|these)\b", state["question"], re.I)):
        return {"search_query": state["question"]}
    turns = "\n".join(f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}" for m in history)
    messages = [{"role": "system", "content": REWRITE_SYSTEM},
                {"role": "user", "content": f"Conversation:\n{turns}\n\nLast question: {state['question']}"}]
    try:
        result = chat(messages, purpose="rewrite", query_id=state["query_id"], max_tokens=150)
        rewritten = strip_think(result.text).strip().strip('"')
    except LLMError:  # includes QuotaExhausted: searching with the raw question still works
        rewritten = ""
    return {"search_query": rewritten or state["question"]}


def retrieve_node(state: QAState) -> QAState:
    t0 = time.perf_counter()
    hits = retrieve(state["search_query"], state.get("doc_ids"), state["strategy"])
    return {"hits": [asdict(h) for h in hits], "retrieval_ms": int((time.perf_counter() - t0) * 1000)}


def gate_node(state: QAState) -> QAState:
    reason = gate(state["hits"])
    return {"refused": True, "reason": reason} if reason else {"refused": False}


def answer_node(state: QAState) -> QAState:
    writer = get_stream_writer()
    attempts = state.get("attempts", 0)
    retry = attempts > 0
    writer(_event("status", stage="retrying" if retry else "answering"))  # UI clears the draft here

    hits = [Hit(**h) for h in state["hits"]]
    cited = cited_labels(str(state.get("draft", {}).get("answer", "")))
    messages = build_messages(state["search_query"], hits, cited if retry else None)
    if retry:
        messages += [{"role": "assistant", "content": state.get("raw", "")}, retry_message(state["failures"])]
    buffer, shown = "", ""
    try:
        stream = chat_stream(messages, purpose="verify_retry" if retry else "answer",
                             query_id=state["query_id"], json_mode=True, max_tokens=900 if retry else 1500)
        for delta in stream:
            buffer += delta
            text = answer_prefix(strip_think(buffer)).split("{", 1)[0]
            if len(text) > len(shown):                   # stream only the human-readable answer field
                writer(_event("token", text=text[len(shown):]))
                shown = text
        result = stream.result
    except QuotaExhausted as exc:                        # raised before any token is streamed
        return {"refused": True, "reason": quota_reason(exc), "attempts": attempts + 1}

    draft = parse_json(buffer)
    if draft and isinstance(draft.get("answer"), str):
        # Canonicalize suffixed quote keys (e.g. "C1_Other" -> "C1"), preferring exact labels.
        if isinstance(draft.get("quotes"), dict):
            canon: dict[str, str] = {}
            for k, v in draft["quotes"].items():
                key = str(k).strip()
                m = re.match(r"(C\d+)(?:_|$)", key)
                if m and isinstance(v, str) and v.strip() and (key == m.group(1) or m.group(1) not in canon):
                    canon[m.group(1)] = v
            if canon:
                draft["quotes"] = canon
        # Some models use redundant curly brackets or nest one formula inside another.
        answer = re.sub(r"\}\s+\}", "}}", draft["answer"])
        for _ in range(3):
            unwrapped = re.sub(r"(\{\{[^{}]*)\{\{([^{}]+)\}\}", r"\1(\2)", answer)
            if unwrapped == answer:
                break
            answer = unwrapped
        if not cited_labels(answer) and isinstance(draft.get("quotes"), dict):
            # Only use explicitly supplied source labels. Quotes and operands still have to verify.
            refs = "".join(f"[{k}]" for k in draft["quotes"] if re.fullmatch(r"C\d+", k))
            if refs:
                answer = re.sub(r"([.!?])(?=\s|$)|(?<=[^.!?])$", r" " + refs + r"\1", answer.strip())
        draft["answer"] = re.sub(r"(?<=\{\{)\(\{{1,2}([0-9., +*/()-]+)\}{1,2}\)", r"(\1)", answer)
    return {"raw": buffer, "draft": draft or {}, "attempts": attempts + 1,
            "failures": [] if draft else ["the response was not a valid JSON object"],
            "provider": result.provider, "model": result.model}


def verify_node(state: QAState) -> QAState:
    get_stream_writer()(_event("status", stage="verifying"))
    draft = state.get("draft") or {}
    if not draft:
        return {}  # keep the JSON parse failure set by answer_node
    if draft.get("refuse"):
        return {"refused": True, "reason": str(draft.get("reason") or "The evidence does not answer the question.")}
    return {"failures": verify(draft, _evidence(state["hits"]))}


def finalize_node(state: QAState) -> QAState:
    by_label = dict(zip(labels(state["hits"]), state["hits"]))
    answer, citations = renumber(render_answer(str(state["draft"]["answer"])), by_label)
    return {"answer": answer, "citations": citations, "refused": False}


def refuse_node(state: QAState) -> QAState:
    return {"refused": True,
            "reason": "The answer could not be verified against the evidence: " + "; ".join(state["failures"][:5])}


def finish_node(state: QAState) -> QAState:
    """Record the turn's outcome in the conversation so follow-ups can refer to it, and drop the
    oldest messages (add_messages deletes on RemoveMessage) so stored state stays bounded."""
    text = state.get("reason") if state.get("refused") else state.get("answer")
    old = state.get("messages", [])
    drop = old[:max(len(old) + 1 - MAX_STORED_MESSAGES, 0)]
    return {"messages": [RemoveMessage(id=m.id) for m in drop] + [AIMessage(content=text or "")]}


def _after_gate(state: QAState) -> str:
    return "finish" if state.get("refused") else "answer"


def _after_answer(state: QAState) -> str:
    return "finish" if state.get("refused") else "verify"


def _after_verify(state: QAState) -> str:
    if state.get("refused"):
        return "finish"
    if not state.get("failures"):
        return "finalize"
    return "answer" if state.get("attempts", 0) < MAX_ATTEMPTS else "refuse"


@cache
def _graph():
    builder = StateGraph(QAState)
    builder.add_node("contextualize", contextualize_node)
    # Qdrant / Postgres hiccups: retried with backoff (LangGraph's default retry_on skips
    # programming errors such as ValueError).
    builder.add_node("retrieve", retrieve_node, retry_policy=RetryPolicy(max_attempts=3))
    builder.add_node("gate", gate_node)
    # The client already retries and falls back across providers before the first token; this
    # retries once more when a stream breaks midway (LLMError). The repeated "answering" status
    # tells the UI to clear the partial draft. QuotaExhausted is handled inside the node.
    builder.add_node("answer", answer_node, retry_policy=RetryPolicy(max_attempts=2, retry_on=LLMError))
    builder.add_node("verify", verify_node)
    builder.add_node("finalize", finalize_node)
    builder.add_node("refuse", refuse_node)
    builder.add_node("finish", finish_node)
    builder.add_edge(START, "contextualize")
    builder.add_edge("contextualize", "retrieve")
    builder.add_edge("retrieve", "gate")
    builder.add_conditional_edges("gate", _after_gate, ["answer", "finish"])
    builder.add_conditional_edges("answer", _after_answer, ["verify", "finish"])
    builder.add_conditional_edges("verify", _after_verify, ["finalize", "answer", "refuse", "finish"])
    builder.add_edge("finalize", "finish")
    builder.add_edge("refuse", "finish")
    builder.add_edge("finish", END)

    return builder.compile(checkpointer=_saver())


@cache
def _saver() -> PostgresSaver:
    db.pool.open()
    saver = PostgresSaver(db.pool)  # shared pool already uses autocommit=True and dict_row
    saver.setup()                   # creates checkpoint tables once (idempotent)
    return saver


def prune_checkpoints() -> int:
    """Keep only the latest checkpoint of every conversation: enough to continue it or resume a
    crashed run, without the per-step history. Called periodically by the worker; returns the
    number of threads pruned."""
    saver = _saver()
    thread_ids = [r["thread_id"] for r in db.fetch_all("SELECT DISTINCT thread_id FROM checkpoints")]
    if thread_ids:
        saver.prune(thread_ids, strategy="keep_latest")
    return len(thread_ids)


def delete_thread(thread_id: str) -> None:
    """Forget a conversation: every checkpoint and pending write of the thread."""
    _saver().delete_thread(str(thread_id))


# ---------- public entry point ----------

def answer_question(question: str, doc_ids: list[str] | None, query_id: str,
                    strategy: str | None = None, thread_id: str | None = None) -> Iterator[dict]:
    """Run the Q&A graph and yield status/token/final/error events.

    thread_id groups questions into one conversation (default: a new one per query).
    The API creates the queries row (id = query_id) first; this fills it in when the run ends.
    """
    t0 = time.perf_counter()
    query_id = str(query_id)  # the API passes a UUID; state and events use plain strings
    doc_ids = [str(d) for d in doc_ids] if doc_ids else None
    thread_id = str(thread_id or query_id)
    strategy = strategy or settings.retrieval_strategy
    try:
        graph = _graph()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = graph.get_state(config)
        if snapshot.next and snapshot.values.get("query_id") == query_id:
            start = None  # this query crashed mid-run: resume from its last checkpoint
        else:
            # New turn: reset every per-question field; `messages` keeps the conversation.
            start = {"messages": [HumanMessage(content=question)], "question": question,
                     "search_query": question, "doc_ids": doc_ids, "query_id": query_id,
                     "strategy": strategy, "hits": [], "retrieval_ms": 0, "raw": "", "draft": {},
                     "failures": [], "attempts": 0, "refused": False, "reason": "", "answer": "",
                     "citations": [], "provider": None, "model": None}
        state = snapshot.values
        for mode, event in graph.stream(start, config, stream_mode=["custom", "values"]):
            if mode == "values":
                state = event
            else:
                yield event

        usage = db.fetch_one(
            """SELECT coalesce(sum(prompt_tokens), 0)::int AS prompt_tokens,
                      coalesce(sum(completion_tokens), 0)::int AS completion_tokens,
                      coalesce(sum(latency_ms) FILTER (WHERE purpose IN ('answer', 'verify_retry')), 0)::int AS model_ms,
                      count(*) FILTER (WHERE purpose='verify_retry') AS retries
               FROM llm_calls WHERE query_id = %s""",
            (query_id,),
        )
        total_ms = int((time.perf_counter() - t0) * 1000)
        refused = bool(state.get("refused"))
        final = {
            "query_id": query_id,
            "thread_id": thread_id,  # send it back with the next question to continue the conversation
            "answer": "" if refused else state.get("answer", ""),
            "refused": refused,
            "reason": state.get("reason") if refused else None,
            "citations": [] if refused else state.get("citations", []),
            "usage": {**usage, "retrieval_ms": state.get("retrieval_ms"), "total_ms": total_ms,
                      "provider": state.get("provider"), "model": state.get("model")},
        }
        db.execute(
            """UPDATE queries SET strategy = %s, answer = %s, citations = %s, refused = %s,
                      refusal_reason = %s, retrieval_ms = %s, total_ms = %s, prompt_tokens = %s,
                      completion_tokens = %s, status = 'done'
               WHERE id = %s""",
            (state.get("strategy", strategy), final["answer"], Jsonb(final["citations"]), refused, final["reason"],
             state.get("retrieval_ms"), total_ms, usage["prompt_tokens"], usage["completion_tokens"], query_id),
        )
        yield _event("final", **final)
    except Exception as exc:  # report every failure to the client and the queries table
        try:
            db.execute("UPDATE queries SET status = 'failed', error = %s, total_ms = %s WHERE id = %s",
                       (repr(exc), int((time.perf_counter() - t0) * 1000), query_id))
        except Exception:
            pass  # the database itself may be what failed; the client still gets the error event
        yield _event("error", message=str(exc) or repr(exc))
