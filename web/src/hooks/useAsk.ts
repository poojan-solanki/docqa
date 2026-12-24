/**
 * Q&A threads + streaming.
 * POST /api/ask returns SSE; EventSource cannot POST, so we read the fetch body through
 * eventsource-parser. `token` events build a draft, `final` replaces it with the verified answer.
 * Threads live in localStorage. The backend returns `thread_id` in `final`; we send it with the
 * next question of the same thread so follow-ups keep context. A new thread omits it.
 */
import { useCallback, useEffect, useRef, useState } from "react"
import { EventSourceParserStream } from "eventsource-parser/stream"
import { MOCK, loadMock, type AskEvent, type FinalAnswer } from "@/lib/api"

export type Stage = "retrieving" | "answering" | "verifying" | "retrying"

export interface Turn {
  id: string
  question: string
  stage: Stage | null // null once finished
  draft: string
  final?: FinalAnswer
  error?: string
}

export interface Thread {
  id: string
  title: string
  docIds: string[] // documents the thread is scoped to; empty = all
  serverThreadId?: string // thread_id from the last `final` event
  turns: Turn[]
  updatedAt: number
}

async function* streamAsk(body: object, signal: AbortSignal): AsyncGenerator<AskEvent> {
  const res = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok || !res.body) throw new Error(`ask failed: ${res.status} ${res.statusText}`)
  const reader = res.body.pipeThrough(new TextDecoderStream()).pipeThrough(new EventSourceParserStream()).getReader()
  while (true) {
    const { done, value } = await reader.read()
    if (done) return
    yield { event: value.event, data: JSON.parse(value.data) } as AskEvent
  }
}

const KEY = "docqa.threads"
const load = (): Thread[] => {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? "[]")
  } catch {
    return []
  }
}
const blank = (docIds: string[] = []): Thread => ({ id: crypto.randomUUID(), title: "New chat", docIds, turns: [], updatedAt: Date.now() })

export function useAsk() {
  const [threads, setThreads] = useState<Thread[]>(() => {
    const saved = load()
    return saved.length ? saved : [blank()]
  })
  const [currentId, setCurrentId] = useState(() => threads[0].id)
  const abort = useRef<AbortController | null>(null)
  const current = threads.find((t) => t.id === currentId) ?? threads[0]
  const busy = current.turns.some((t) => t.stage !== null)

  // Persist finished turns only (drop in-flight drafts so a reload never shows a stuck spinner).
  useEffect(() => {
    const done = threads.map((t) => ({ ...t, turns: t.turns.filter((u) => u.stage === null) }))
    localStorage.setItem(KEY, JSON.stringify(done.slice(0, 30)))
  }, [threads])

  const patchThread = useCallback((id: string, fn: (t: Thread) => Thread) => {
    setThreads((all) => all.map((t) => (t.id === id ? { ...fn(t), updatedAt: Date.now() } : t)))
  }, [])

  const patchTurn = useCallback(
    (threadId: string, turnId: string, fn: (u: Turn) => Turn) =>
      patchThread(threadId, (t) => ({ ...t, turns: t.turns.map((u) => (u.id === turnId ? fn(u) : u)) })),
    [patchThread],
  )

  const ask = useCallback(
    async (question: string) => {
      const thread = current
      const turn: Turn = { id: crypto.randomUUID(), question, stage: "retrieving", draft: "" }
      patchThread(thread.id, (t) => ({
        ...t,
        title: t.turns.length ? t.title : question.slice(0, 60),
        turns: [...t.turns, turn],
      }))
      abort.current = new AbortController()
      const signal = abort.current.signal
      const body = { question, doc_ids: thread.docIds.length ? thread.docIds : undefined, thread_id: thread.serverThreadId }
      try {
        const events = MOCK ? (await loadMock()).ask(question, signal, thread.serverThreadId) : streamAsk(body, signal)
        for await (const ev of events) {
          // "retrying" restarts generation, so the old draft is cleared (backend contract)
          if (ev.event === "status")
            patchTurn(thread.id, turn.id, (u) => ({ ...u, stage: ev.data.stage, draft: ev.data.stage === "retrying" ? "" : u.draft }))
          else if (ev.event === "token") patchTurn(thread.id, turn.id, (u) => ({ ...u, draft: u.draft + ev.data.text }))
          else if (ev.event === "final") {
            patchTurn(thread.id, turn.id, (u) => ({ ...u, final: ev.data, stage: null }))
            const tid = ev.data.thread_id
            if (tid) patchThread(thread.id, (t) => ({ ...t, serverThreadId: tid }))
          }
          else if (ev.event === "error") patchTurn(thread.id, turn.id, (u) => ({ ...u, error: ev.data.message, stage: null }))
        }
      } catch (e) {
        const message = signal.aborted ? "Stopped." : e instanceof Error ? e.message : String(e)
        patchTurn(thread.id, turn.id, (u) => ({ ...u, error: message, stage: null }))
      } finally {
        // a stream that ended without final/error still has to leave the loading state
        patchTurn(thread.id, turn.id, (u) => (u.stage ? { ...u, stage: null, error: u.error ?? "Stream ended early." } : u))
      }
    },
    [current, patchThread, patchTurn],
  )

  const stop = useCallback(() => abort.current?.abort(), [])

  const newThread = useCallback((docIds: string[] = []) => {
    const t = blank(docIds)
    setThreads((all) => [t, ...all])
    setCurrentId(t.id)
  }, [])

  const setScope = useCallback((docIds: string[]) => patchThread(current.id, (t) => ({ ...t, docIds })), [current.id, patchThread])

  const deleteThread = useCallback(
    (id: string) =>
      setThreads((all) => {
        const rest = all.filter((t) => t.id !== id)
        const next = rest.length ? rest : [blank()]
        if (id === currentId) setCurrentId(next[0].id)
        return next
      }),
    [currentId],
  )

  return { threads, current, setCurrentId, newThread, deleteThread, setScope, ask, stop, busy }
}
