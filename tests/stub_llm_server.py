"""Tiny OpenAI-compatible server for resilience tests, scripted per provider.

Each provider gets its own base URL `http://127.0.0.1:<port>/<name>`. A test queues actions with
`script(name, *actions)`; every request pops the next action, and the last one repeats.
Every request body is recorded in `calls[name]`.

Actions:
    ok(text)                      normal chat completion (or a streamed one if the request asks)
    rate_limit(message, retry_after=None)   429 (Retry-After header only when given)
    status(code, message)         any error status (402, 400, 500, ...)
    TIMEOUT                       sleep longer than the client timeout
"""

import asyncio
import json
import socket
import threading
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

PROMPT_TOKENS, COMPLETION_TOKENS = 11, 7  # usage reported by every successful reply
TIMEOUT_SLEEP_SECONDS = 3                 # tests set the client timeout to 1 s

app = FastAPI()
scripts: dict[str, list[dict]] = {}
calls: dict[str, list[dict]] = {}


def ok(text: str = "stub answer") -> dict:
    return {"kind": "ok", "text": text}


def rate_limit(message: str, retry_after: str | None = None) -> dict:
    return {"kind": "error", "code": 429, "message": message,
            "headers": {"retry-after": retry_after} if retry_after else {}}


def status(code: int, message: str) -> dict:
    return {"kind": "error", "code": code, "message": message, "headers": {}}


TIMEOUT = {"kind": "timeout"}


def script(name: str, *actions: dict) -> None:
    scripts[name] = list(actions)
    calls[name] = []


def _sse(text: str, model: str):
    """OpenAI streaming format: content deltas, then a usage-only chunk, then [DONE]."""
    base = {"id": "stub", "object": "chat.completion.chunk", "created": 0, "model": model}
    for i in range(0, len(text), 4):
        delta = {"index": 0, "delta": {"content": text[i:i + 4]}, "finish_reason": None}
        yield f"data: {json.dumps({**base, 'choices': [delta]})}\n\n"
    usage = {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": COMPLETION_TOKENS,
             "total_tokens": PROMPT_TOKENS + COMPLETION_TOKENS}
    yield f"data: {json.dumps({**base, 'choices': [], 'usage': usage})}\n\n"
    yield "data: [DONE]\n\n"


@app.post("/{name}/chat/completions")
async def completions(name: str, request: Request):
    body = await request.json()
    calls.setdefault(name, []).append(body)
    queue = scripts.get(name) or [status(500, f"no script for {name}")]
    action = queue.pop(0) if len(queue) > 1 else queue[0]  # the last action repeats

    if action["kind"] == "timeout":
        await asyncio.sleep(TIMEOUT_SLEEP_SECONDS)  # async: the server keeps serving other requests
        action = ok("too late")
    if action["kind"] == "error":
        error = {"error": {"message": action["message"], "type": "stub", "code": action["code"]}}
        return JSONResponse(error, status_code=action["code"], headers=action["headers"])
    if body.get("stream"):
        return StreamingResponse(_sse(action["text"], body["model"]), media_type="text/event-stream")
    return {"id": "stub", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": action["text"]}}],
            "usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": COMPLETION_TOKENS,
                      "total_tokens": PROMPT_TOKENS + COMPLETION_TOKENS}}


def start() -> tuple[str, uvicorn.Server]:
    """Run the server in a daemon thread on a free port. Returns (root URL, server)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}", server
