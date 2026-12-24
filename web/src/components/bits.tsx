/** Small shared pieces: number formatting, status dot, count-up number, pipeline bar. */
import { useEffect, useRef } from "react"
import { animate, useReducedMotion } from "motion/react"
import type { DocStatus, DocumentRow } from "@/lib/api"
import { cn } from "@/lib/utils"

export const fmtInt = (n: number) => n.toLocaleString("en-US")
export const fmtCompact = (n: number) => Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(n)
export const fmtMs = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(ms >= 10_000 ? 0 : 1)} s` : `${Math.round(ms)} ms`)
export const fmtAgo = (iso: string) => {
  const s = (Date.now() - new Date(iso).getTime()) / 1000
  if (s < 60) return "just now"
  if (s < 3600) return `${Math.floor(s / 60)}m ago`
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`
  return `${Math.floor(s / 86400)}d ago`
}

// One colour per document status; `live` statuses get the breathing ring.
export const STATUS: Record<DocStatus, { label: string; color: string; live?: boolean }> = {
  queued: { label: "Queued", color: "text-idle" },
  processing: { label: "Processing", color: "text-brand-text", live: true },
  done: { label: "Ready", color: "text-ok" },
  partial: { label: "Partial", color: "text-warn" },
  failed: { label: "Failed", color: "text-bad" },
  paused: { label: "Paused", color: "text-idle" },
}

export function StatusDot({ className, live }: { className?: string; live?: boolean }) {
  return (
    <span className={cn("relative inline-flex size-2 shrink-0 rounded-full bg-current", live && "dot-live", className)} aria-hidden />
  )
}

/**
 * Animates from the number currently on screen to `value` whenever `value` changes, so a
 * refetch mid-animation continues smoothly instead of restarting from 0 or jumping.
 */
export function CountUp({ value, format = fmtInt, className }: { value: number; format?: (n: number) => string; className?: string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const shown = useRef(0)
  const reduce = useReducedMotion()
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const render = (v: number) => {
      shown.current = v
      el.textContent = format(Math.round(v))
    }
    if (reduce || shown.current === value) return render(value)
    const controls = animate(shown.current, value, { duration: 0.8, ease: [0.22, 1, 0.36, 1], onUpdate: render })
    return () => controls.stop()
  }, [value, format, reduce])
  return <span ref={ref} className={cn("num", className)}>{format(0)}</span>
}

/**
 * Per-document pipeline: Queue | Pages (parse + embed, fills page by page) | Finalize.
 * Fills use transform: scaleX with a long CSS transition, so 1.5 s polls blend into one
 * continuous motion (compositor-only, no layout). Failed pages show as a red tail.
 */
export function Pipeline({ doc }: { doc: DocumentRow }) {
  const total = doc.page_count || 1
  const finished = doc.status === "done" || doc.status === "partial"
  const finalizing = doc.stage === "finalizing"
  const running = doc.status === "processing"
  const pageFrac = finished ? 1 : Math.min(1, doc.pages_done / total)
  const failFrac = doc.pages_failed / total

  const label = (() => {
    if (doc.status === "queued") return doc.stage === "retry queued" ? "Retry queued" : "Waiting for a worker"
    if (running && finalizing) return "Finalizing: stitching tables, writing flags"
    if (running) return `Parsing and embedding · ${doc.pages_done}/${total}`
    if (doc.status === "failed") return doc.stage ?? "Failed"
    if (doc.status === "partial") return `${doc.pages_done}/${total} pages, ${doc.pages_failed} failed`
    if (doc.status === "paused") return "Paused"
    return `${total} ${total === 1 ? "page" : "pages"} indexed`
  })()

  return (
    <div className="flex min-w-48 flex-col gap-1.5">
      <div className="flex h-1.5 gap-[3px]">
        <Bar className="w-5" fill={doc.status === "queued" ? 0 : 1} active={doc.status === "queued"} color="bg-ok" />
        <div className={cn("relative flex-1 overflow-hidden rounded-full bg-muted", running && !finalizing && "bar-sheen")}>
          <Fill frac={pageFrac} color={finished ? "bg-ok" : "bg-brand"} />
          {failFrac > 0 && (
            <div className="absolute inset-y-0 bg-bad" style={{ left: `${pageFrac * 100}%`, width: `${Math.max(failFrac * 100, 2)}%` }} />
          )}
        </div>
        <Bar
          className="w-5"
          fill={finished ? 1 : finalizing ? 0.5 : 0}
          active={running && finalizing}
          color={finished ? "bg-ok" : "bg-brand"}
        />
      </div>
      <span className={cn("truncate text-[11.5px] text-muted-foreground tabular-nums", doc.status === "failed" && "text-bad")}>{label}</span>
    </div>
  )
}

function Fill({ frac, color }: { frac: number; color: string }) {
  return (
    <div
      className={cn("absolute inset-0 origin-left transition-[transform,background-color] duration-[1400ms] ease-[cubic-bezier(0.25,0.1,0.25,1)] motion-reduce:transition-none", color)}
      style={{ transform: `scaleX(${frac})` }}
    />
  )
}

function Bar({ fill, active, color, className }: { fill: number; active?: boolean; color: string; className?: string }) {
  return (
    <div className={cn("relative overflow-hidden rounded-full bg-muted", active && "bar-sheen", className)}>
      <Fill frac={fill} color={color} />
    </div>
  )
}

/** Shimmering placeholder block. */
export function Shimmer({ className }: { className?: string }) {
  return <div className={cn("shimmer rounded-md", className)} />
}
