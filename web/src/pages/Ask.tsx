/**
 * Ask: resizable split. Left = thread (questions, streaming answers, citation chips, sources).
 * Right = viewer that jumps to the cited page and highlights every bbox of the citation.
 * Table citations also open the extracted table in a drawer over the viewer.
 */
import { useEffect, useMemo, useRef, useState } from "react"
import { useSearchParams } from "react-router"
import { AnimatePresence, motion } from "motion/react"
import {
  ArrowUp, Check, ChevronDown, CircleSlash, FileText, Files, History, Plus, Square, Table2, Trash2, X,
} from "lucide-react"
import { api, type Citation } from "@/lib/api"
import { useAsk, type Stage, type Turn } from "@/hooks/useAsk"
import { useDocuments } from "@/hooks/useDocuments"
import { Viewer } from "@/components/Viewer"
import { TableView } from "@/components/TableDialog"
import { fmtAgo, fmtInt, fmtMs } from "@/components/bits"
import { Button } from "@/components/ui/button"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card"
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable"
import {
  DropdownMenu, DropdownMenuCheckboxItem, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel,
  DropdownMenuSeparator, DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { cn } from "@/lib/utils"

const SUGGESTIONS = [
  "What retriever and generator does RAG use?",
  "How does RAG score on Natural Questions compared to DPR?",
  "What was Apple's revenue in 2025?", // trap: shows the refusal state
]

interface Focus {
  docId: string
  page: number
  citation: Citation | null
}

export default function Ask() {
  const { threads, current, setCurrentId, newThread, deleteThread, setScope, ask, stop, busy } = useAsk()
  const { data: docs = [] } = useDocuments()
  const [focus, setFocus] = useState<Focus | null>(null)
  const [tableId, setTableId] = useState<string | null>(null)
  const [params, setParams] = useSearchParams()
  const bottom = useRef<HTMLDivElement>(null)

  // /ask?doc=<id> (from Library or the palette): scope a thread to that document and open it.
  useEffect(() => {
    const doc = params.get("doc")
    if (!doc) return
    if (current.turns.length) newThread([doc])
    else setScope([doc])
    setFocus({ docId: doc, page: 1, citation: null })
    setParams({}, { replace: true })
  }, [params, current.turns.length, newThread, setScope, setParams])

  // New question or final answer: smooth scroll. While tokens stream: pin to the bottom
  // instantly (only if the reader is already near it), because many overlapping smooth
  // scrolls per second are what makes streaming look jittery.
  const last = current.turns.at(-1)
  const scroller = useRef<HTMLDivElement>(null)
  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" })
  }, [current.id, current.turns.length, last?.final])
  useEffect(() => {
    const el = scroller.current
    if (el && el.scrollHeight - el.scrollTop - el.clientHeight < 200) el.scrollTop = el.scrollHeight
  }, [last?.draft.length])

  const open = (c: Citation) => {
    setFocus({ docId: c.doc_id, page: c.page_no, citation: c })
    setTableId(c.kind === "table" && c.table_id ? c.table_id : null)
  }

  const viewerDoc = useMemo(() => {
    const d = docs.find((x) => x.id === focus?.docId)
    return d ? { id: d.id, filename: d.filename, mime: d.mime, url: api.fileUrl(d) } : null
  }, [docs, focus?.docId])

  return (
    <ResizablePanelGroup orientation="horizontal" className="h-full">
      <ResizablePanel defaultSize="46%" minSize="30%">
        <div className="flex h-full flex-col">
          <div className="flex h-11 shrink-0 items-center gap-2 border-b px-3">
            <ThreadMenu threads={threads} currentId={current.id} onPick={setCurrentId} onDelete={deleteThread} />
            <ScopeMenu
              docIds={current.docIds}
              docs={docs.filter((d) => d.pages_done > 0)}
              onChange={setScope}
            />
            <Button variant="ghost" size="sm" className="ml-auto" onClick={() => newThread()} disabled={busy}>
              <Plus /> New chat
            </Button>
          </div>

          <div ref={scroller} className="flex-1 overflow-y-auto">
            <div className="mx-auto flex max-w-3xl flex-col gap-8 px-5 py-6">
              {current.turns.length === 0 && <EmptyState onAsk={ask} />}
              {current.turns.map((t) => (
                <TurnView key={t.id} turn={t} active={focus?.citation} onOpen={open} onRetry={() => ask(t.question)} />
              ))}
              <div ref={bottom} />
            </div>
          </div>

          <Composer onAsk={ask} onStop={stop} busy={busy} followUp={current.turns.length > 0} />
        </div>
      </ResizablePanel>
      <ResizableHandle className="transition-colors hover:bg-brand/60 data-[separator=active]:bg-brand" />
      <ResizablePanel defaultSize="54%" minSize="28%">
        <Viewer
          doc={viewerDoc}
          page={focus?.page ?? 1}
          highlights={focus?.citation?.bboxes ?? []}
          onPage={(page) => focus && setFocus({ ...focus, page })}
        >
          <AnimatePresence>
            {tableId && (
              <motion.div
                initial={{ y: "100%" }}
                animate={{ y: 0 }}
                exit={{ y: "100%" }}
                transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
                className="absolute inset-x-0 bottom-0 max-h-[55%] overflow-hidden rounded-t-2xl border-t bg-popover shadow-[0_-20px_40px_-20px_oklch(0_0_0/50%)]"
              >
                <div className="flex items-center gap-2 border-b px-4 py-2.5 text-sm">
                  <Table2 className="size-4 text-brand-text" />
                  <span className="font-medium">Extracted table</span>
                  <span className="text-xs text-muted-foreground">exact cells, as stored</span>
                  <Button variant="ghost" size="icon-sm" className="ml-auto" aria-label="Close table" onClick={() => setTableId(null)}>
                    <X />
                  </Button>
                </div>
                <div className="max-h-[calc(55vh-3rem)] overflow-auto p-4">
                  <TableView tableId={tableId} />
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </Viewer>
      </ResizablePanel>
    </ResizablePanelGroup>
  )
}

function EmptyState({ onAsk }: { onAsk: (q: string) => void }) {
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="flex flex-col gap-5 pt-[12vh]">
      <div>
        <h2 className="text-2xl font-semibold tracking-tight">Ask your documents</h2>
        <p className="mt-1.5 max-w-md text-sm text-muted-foreground">
          Every claim links to its page and region. If the evidence is not there, you get a clear "not found" instead of a guess.
        </p>
      </div>
      <div className="flex flex-col gap-2">
        {SUGGESTIONS.map((s, i) => (
          <motion.button
            key={s}
            initial={{ opacity: 0, x: -8 }}
            animate={{ opacity: 1, x: 0, transition: { delay: 0.08 + i * 0.06 } }}
            whileHover={{ x: 3 }}
            transition={{ type: "spring", stiffness: 260, damping: 26 }}
            onClick={() => onAsk(s)}
            className="group flex items-center gap-3 rounded-xl border bg-surface px-4 py-3 text-left text-sm transition-colors hover:border-foreground/20"
          >
            <ArrowUp className="size-3.5 rotate-45 text-muted-foreground transition-colors group-hover:text-brand-text" />
            {s}
          </motion.button>
        ))}
      </div>
    </motion.div>
  )
}

const STAGES: { id: Stage; label: string }[] = [
  { id: "retrieving", label: "Retrieving" },
  { id: "answering", label: "Answering" },
  { id: "verifying", label: "Verifying citations" },
]

/** Retrieving → Answering → Verifying, with the active step breathing and finished steps checked. */
function StageSteps({ stage }: { stage: Stage }) {
  const idx = stage === "retrying" ? 1 : STAGES.findIndex((s) => s.id === stage)
  return (
    <div className="flex items-center gap-3 text-xs" aria-live="polite">
      {STAGES.map((s, i) => (
        <div key={s.id} className="flex items-center gap-1.5">
          <span className={cn("relative grid size-4 place-items-center rounded-full border transition-colors", i < idx && "border-ok/40 bg-ok/15 text-ok", i === idx && "border-brand/50 text-brand-text")}>
            {i < idx ? (
              <Check className="size-2.5" strokeWidth={3} />
            ) : i === idx ? (
              <span className="dot-live relative size-1.5 rounded-full bg-current" />
            ) : null}
          </span>
          <span className={cn(i === idx ? "text-foreground" : "text-muted-foreground")}>
            {i === idx && stage === "retrying" ? "Retrying with stricter prompt" : s.label}
          </span>
          {i < STAGES.length - 1 && <span className="ml-1.5 h-px w-4 bg-border" />}
        </div>
      ))}
    </div>
  )
}

function TurnView({ turn, active, onOpen, onRetry }: { turn: Turn; active?: Citation | null; onOpen: (c: Citation) => void; onRetry: () => void }) {
  const f = turn.final
  return (
    <motion.section initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="flex flex-col gap-3">
      <h3 className="text-[17px] leading-snug font-semibold tracking-tight">{turn.question}</h3>

      {turn.stage && <StageSteps stage={turn.stage} />}

      {/* Draft while streaming: rotating border + caret. Replaced by the verified answer. */}
      {!f && !turn.error && (turn.draft || turn.stage) && (
        <div className={cn("rounded-xl p-4 text-[14.5px] leading-7", turn.draft ? "stream-border" : "")}>
          {turn.draft ? (
            <>
              <AnswerText text={turn.draft} />
              <span className="caret" />
              <div className="mt-2 text-[11px] tracking-wide text-muted-foreground uppercase">Draft · citations are checked before it is final</div>
            </>
          ) : (
            <div className="flex flex-col gap-2">
              {[92, 78, 64].map((w) => (
                <div key={w} className="shimmer h-3.5 rounded" style={{ width: `${w}%` }} />
              ))}
            </div>
          )}
        </div>
      )}

      {turn.error && (
        <div className="flex items-center gap-3 rounded-xl border border-bad/30 bg-bad/8 px-4 py-3 text-sm">
          <span className="flex-1 text-muted-foreground">{turn.error}</span>
          <Button size="sm" variant="outline" onClick={onRetry}>Try again</Button>
        </div>
      )}

      {f?.refused && (
        <motion.div
          initial={{ opacity: 0, scale: 0.98 }}
          animate={{ opacity: 1, scale: 1 }}
          className="flex gap-3 rounded-xl border border-dashed bg-surface/60 p-4"
        >
          <div className="grid size-8 shrink-0 place-items-center rounded-lg bg-muted text-muted-foreground">
            <CircleSlash className="size-4" />
          </div>
          <div className="text-sm">
            <div className="font-medium">{f.reason?.startsWith("LLM quota") ? "Model temporarily unavailable"
              : f.reason?.startsWith("The answer could not be verified") ? "Could not verify answer" : "Not in the documents"}</div>
            <p className="mt-1 leading-6 text-muted-foreground">{f.reason ?? "No passage supports an answer to this question."}</p>
          </div>
        </motion.div>
      )}

      {f && !f.refused && (
        <motion.div initial={{ opacity: 0.6 }} animate={{ opacity: 1 }} className="flex flex-col gap-4">
          <div className="text-[14.5px] leading-7 whitespace-pre-wrap">
            <AnswerText text={f.answer} citations={f.citations} active={active} onOpen={onOpen} />
          </div>
          {f.citations.map((c) => {
            const image = /\.(?:jpe?g|png)$/i.test(c.doc_name)
            if (!image && (c.kind !== "figure" || !c.bboxes.length)) return null
            if (image && f.citations.find((item) => item.doc_id === c.doc_id) !== c) return null
            return (
              <button
                key={c.chunk_id}
                type="button"
                onClick={() => onOpen(c)}
                aria-label={`Open figure from ${c.doc_name}, page ${c.page_no}`}
                className="overflow-hidden rounded-xl border bg-surface text-left hover:border-brand/60"
              >
                <img
                  src={image ? api.fileUrl({ id: c.doc_id }) : `/api/figures/${encodeURIComponent(c.chunk_id)}`}
                  alt={c.snippet || `Figure on page ${c.page_no}`}
                  loading="lazy"
                  onError={(event) => { event.currentTarget.hidden = true }}
                  className="max-h-96 w-full bg-white object-contain"
                />
                <span className="block truncate px-3 py-2 text-xs text-muted-foreground">
                  [{c.n}] {c.doc_name} · p.{c.page_no}
                </span>
              </button>
            )
          })}
          {f.citations.length > 0 && (
            <div className="grid gap-2 sm:grid-cols-2">
              {f.citations.map((c, i) => (
                <motion.button
                  key={c.n}
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0, transition: { delay: 0.15 + i * 0.05 } }}
                  onClick={() => onOpen(c)}
                  className={cn(
                    "group flex flex-col gap-1 rounded-xl border bg-surface p-3 text-left transition-all hover:-translate-y-px hover:border-foreground/20",
                    active?.chunk_id === c.chunk_id && "border-brand/60 ring-1 ring-brand/30",
                  )}
                >
                  <div className="flex items-center gap-2 text-xs">
                    <span className="num grid size-4.5 place-items-center rounded bg-brand/15 text-[10.5px] font-semibold text-brand-text">{c.n}</span>
                    {c.kind === "table" ? <Table2 className="size-3.5 text-muted-foreground" /> : <FileText className="size-3.5 text-muted-foreground" />}
                    <span className="truncate font-medium">{c.doc_name}</span>
                    <span className="num ml-auto shrink-0 text-muted-foreground">p.{c.page_no}</span>
                  </div>
                  <p className="line-clamp-2 text-xs leading-5 text-muted-foreground">{c.snippet}</p>
                </motion.button>
              ))}
            </div>
          )}
          <div className="num flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-muted-foreground">
            <span>{fmtMs(f.usage.total_ms)} total</span>
            {f.usage.retrieval_ms != null && <span>{fmtMs(f.usage.retrieval_ms)} retrieval</span>}
            <span>{fmtInt(f.usage.prompt_tokens + f.usage.completion_tokens)} tokens</span>
            {f.usage.provider && <span>{f.usage.provider} / {f.usage.model}</span>}
          </div>
        </motion.div>
      )}
    </motion.section>
  )
}

/** Splits text on [n] markers; markers become chips (interactive once citations exist). */
function AnswerText({ text, citations, active, onOpen }: { text: string; citations?: Citation[]; active?: Citation | null; onOpen?: (c: Citation) => void }) {
  const parts = text.split(/(\[\d+\])/g)
  return (
    <>
      {parts.map((p, i) => {
        const m = /^\[(\d+)\]$/.exec(p)
        if (!m) return <span key={i}>{p}</span>
        const c = citations?.find((x) => x.n === Number(m[1]))
        return c && onOpen ? (
          <CitationChip key={i} c={c} active={active?.chunk_id === c.chunk_id} onOpen={onOpen} delay={i * 0.02} />
        ) : (
          <span key={i} className="num mx-0.5 inline-grid h-4.5 min-w-4.5 place-items-center rounded bg-muted px-1 align-[1px] text-[10.5px] text-muted-foreground">{m[1]}</span>
        )
      })}
    </>
  )
}

function CitationChip({ c, active, onOpen, delay }: { c: Citation; active: boolean; onOpen: (c: Citation) => void; delay: number }) {
  return (
    <HoverCard openDelay={120} closeDelay={80}>
      <HoverCardTrigger asChild>
        <motion.button
          initial={{ scale: 0.4, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          transition={{ type: "spring", stiffness: 260, damping: 20, delay }}
          whileHover={{ y: -1.5 }}
          whileTap={{ scale: 0.92 }}
          onClick={() => onOpen(c)}
          aria-label={`Citation ${c.n}: ${c.doc_name}, page ${c.page_no}`}
          className={cn(
            "num mx-0.5 inline-grid h-4.5 min-w-4.5 place-items-center rounded px-1 align-[1px] text-[10.5px] font-semibold transition-colors",
            active ? "bg-brand text-primary-foreground" : "bg-brand/15 text-brand-text hover:bg-brand/25",
          )}
        >
          {c.n}
        </motion.button>
      </HoverCardTrigger>
      <HoverCardContent className="w-80" side="top">
        <div className="flex items-center gap-2 text-xs">
          {c.kind === "table" ? <Table2 className="size-3.5 text-brand-text" /> : <FileText className="size-3.5 text-brand-text" />}
          <span className="truncate font-medium">{c.doc_name}</span>
          <span className="num ml-auto text-muted-foreground">page {c.page_no}</span>
        </div>
        <p className="mt-2 border-l-2 border-brand/50 pl-2.5 text-xs leading-5 text-muted-foreground">{c.snippet}</p>
        <p className="mt-2 text-[11px] text-muted-foreground">Click to open {c.kind === "table" ? "the page and the table" : "the page with the region highlighted"}.</p>
      </HoverCardContent>
    </HoverCard>
  )
}

function Composer({ onAsk, onStop, busy, followUp }: { onAsk: (q: string) => void; onStop: () => void; busy: boolean; followUp: boolean }) {
  const [value, setValue] = useState("")
  const ref = useRef<HTMLTextAreaElement>(null)
  const submit = () => {
    const q = value.trim()
    if (!q || busy) return
    onAsk(q)
    setValue("")
  }
  // grow with content up to ~6 lines
  useEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = "auto"
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`
  }, [value])

  return (
    <div className="shrink-0 px-5 pt-2 pb-4">
      <div className="mx-auto max-w-3xl rounded-2xl border bg-surface p-2 shadow-[var(--shadow-panel)] transition-colors focus-within:border-brand/50 focus-within:ring-3 focus-within:ring-brand/15">
        <textarea
          ref={ref}
          rows={1}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault()
              submit()
            }
          }}
          placeholder={followUp ? "Ask a follow-up" : "Ask a question about your documents"}
          aria-label="Question"
          className="block w-full resize-none bg-transparent px-2 py-1.5 text-[14.5px] outline-none placeholder:text-muted-foreground"
        />
        <div className="flex items-center justify-between pl-2">
          <span className="text-[11px] text-muted-foreground">Enter to send · Shift+Enter for a new line</span>
          {/* one button; only the icon swaps, so the composer never shifts */}
          <Button
            size="icon-sm"
            variant={busy ? "secondary" : "default"}
            onClick={busy ? onStop : submit}
            disabled={!busy && !value.trim()}
            aria-label={busy ? "Stop" : "Send"}
          >
            <motion.span key={busy ? "stop" : "send"} initial={{ scale: 0.6, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} transition={{ duration: 0.15 }} className="grid place-items-center">
              {busy ? <Square className="size-3 fill-current" /> : <ArrowUp />}
            </motion.span>
          </Button>
        </div>
      </div>
    </div>
  )
}

function ThreadMenu({ threads, currentId, onPick, onDelete }: {
  threads: { id: string; title: string; turns: unknown[]; updatedAt: number }[]
  currentId: string
  onPick: (id: string) => void
  onDelete: (id: string) => void
}) {
  const current = threads.find((t) => t.id === currentId)
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="ghost" size="sm" className="max-w-60">
          <History className="text-muted-foreground" />
          <span className="truncate">{current?.title ?? "Thread"}</span>
          <ChevronDown className="text-muted-foreground" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="w-80">
        <DropdownMenuLabel>Threads</DropdownMenuLabel>
        {threads.map((t) => (
          <DropdownMenuItem key={t.id} onSelect={() => onPick(t.id)} className="group">
            <span className={cn("size-1.5 shrink-0 rounded-full", t.id === currentId ? "bg-brand" : "bg-transparent")} />
            <span className="flex-1 truncate">{t.title}</span>
            <span className="num text-[11px] text-muted-foreground">{t.turns.length}q · {fmtAgo(new Date(t.updatedAt).toISOString())}</span>
            <button
              aria-label={`Delete thread ${t.title}`}
              className="opacity-0 transition-opacity group-hover:opacity-100 hover:text-bad"
              onClick={(e) => {
                e.stopPropagation()
                onDelete(t.id)
              }}
            >
              <Trash2 className="size-3.5" />
            </button>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

function ScopeMenu({ docIds, docs, onChange }: {
  docIds: string[]
  docs: { id: string; filename: string }[]
  onChange: (ids: string[]) => void
}) {
  const label = docIds.length === 0 ? "All documents" : docIds.length === 1 ? docs.find((d) => d.id === docIds[0])?.filename ?? "1 document" : `${docIds.length} documents`
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="outline" size="sm" className="max-w-56" aria-label="Documents to search">
          <Files className="text-muted-foreground" />
          <span className="truncate">{label}</span>
          <ChevronDown className="text-muted-foreground" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="max-h-80 w-72 overflow-y-auto">
        <DropdownMenuCheckboxItem checked={docIds.length === 0} onCheckedChange={() => onChange([])} onSelect={(e) => e.preventDefault()}>
          All documents
        </DropdownMenuCheckboxItem>
        <DropdownMenuSeparator />
        {docs.map((d) => (
          <DropdownMenuCheckboxItem
            key={d.id}
            checked={docIds.includes(d.id)}
            onSelect={(e) => e.preventDefault()}
            onCheckedChange={(on) => onChange(on ? [...docIds, d.id] : docIds.filter((x) => x !== d.id))}
          >
            <span className="truncate">{d.filename}</span>
          </DropdownMenuCheckboxItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
