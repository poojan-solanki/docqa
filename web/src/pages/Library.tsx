/**
 * Library: upload drop zone, document table with a live pipeline per row, and an expandable
 * detail (page map, flags, tables, entities, failure text, Retry). Polls while ingestion runs.
 */
import { Fragment, useMemo, useRef, useState } from "react"
import { useNavigate } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { AnimatePresence, motion } from "motion/react"
import { toast } from "sonner"
import {
  AlertTriangle, ChevronRight, FileImage, FileText, MessageSquareText, MoreHorizontal, RotateCcw, Search, Table2, Trash2, UploadCloud,
} from "lucide-react"
import { api, type DocumentRow, type PageRow } from "@/lib/api"
import { useDocuments } from "@/hooks/useDocuments"
import { Pipeline, STATUS, Shimmer, StatusDot, fmtAgo, fmtCompact, fmtInt, fmtMs } from "@/components/bits"
import { TableDialog } from "@/components/TableDialog"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  Dialog, DialogClose, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle,
} from "@/components/ui/dialog"
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { cn } from "@/lib/utils"

type Bucket = "active" | "attention" | "ready"
type Filter = "all" | Bucket
// Every document falls in exactly one bucket (by status), so the bucket counts sum to All.
// Flags on a ready document show in its row; they do not move it out of Ready.
const bucket = (d: DocumentRow): Bucket =>
  d.status === "processing" || d.status === "queued" ? "active" : d.status === "done" ? "ready" : "attention"
const FILTERS: { id: Filter; label: string }[] = [
  { id: "all", label: "All" },
  { id: "active", label: "Ingesting" },
  { id: "attention", label: "Needs attention" },
  { id: "ready", label: "Ready" },
]

export default function Library() {
  const { data: docs, isLoading, error } = useDocuments()
  const [filter, setFilter] = useState<Filter>("all")
  const [search, setSearch] = useState("")
  const [expanded, setExpanded] = useState<string | null>(null)
  const [confirmDelete, setConfirmDelete] = useState<DocumentRow | null>(null)
  const qc = useQueryClient()

  const retry = useMutation({
    mutationFn: (d: DocumentRow) => api.retry(d.id),
    onSuccess: (r, d) => {
      toast.success(`Retrying ${d.filename}`, { description: `${r.requeued} pages queued. Finished pages are kept.` })
      qc.invalidateQueries({ queryKey: ["documents"] })
      qc.invalidateQueries({ queryKey: ["document", d.id] })
    },
    onError: (e) => toast.error("Retry failed", { description: String(e) }),
  })
  const remove = useMutation({
    mutationFn: (d: DocumentRow) => api.remove(d.id),
    onSuccess: (_r, d) => {
      toast(`Deleted ${d.filename}`)
      qc.invalidateQueries({ queryKey: ["documents"] })
    },
    onError: (e) => toast.error("Delete failed", { description: String(e) }),
  })

  const rows = useMemo(() => {
    const q = search.trim().toLowerCase()
    return (docs ?? []).filter((d) => (filter === "all" || bucket(d) === filter) && (!q || d.filename.toLowerCase().includes(q)))
  }, [docs, filter, search])

  // Tab counts from the same bucket function used for filtering.
  const counts = useMemo(() => {
    const c: Record<Filter, number> = { all: 0, active: 0, attention: 0, ready: 0 }
    for (const d of docs ?? []) {
      c.all++
      c[bucket(d)]++
    }
    return c
  }, [docs])

  const totals = useMemo(() => {
    const all = docs ?? []
    return {
      pages: all.reduce((a, d) => a + (d.page_count ?? 0), 0),
      tables: all.reduce((a, d) => a + d.tables, 0),
    }
  }, [docs])

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex max-w-[1320px] flex-col gap-5 px-6 py-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold tracking-tight">Library</h1>
            <p className="mt-1 text-sm text-muted-foreground">
              <span className="num text-foreground">{docs?.length ?? 0}</span> documents ·{" "}
              <span className="num text-foreground">{fmtInt(totals.pages)}</span> pages ·{" "}
              <span className="num text-foreground">{fmtInt(totals.tables)}</span> tables extracted
            </p>
          </div>
          <DropZone />
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center rounded-lg border bg-surface p-0.5" role="tablist" aria-label="Filter documents">
            {FILTERS.map((f) => {
              const count = counts[f.id]
              const active = filter === f.id
              return (
                <button
                  key={f.id}
                  role="tab"
                  aria-selected={active}
                  onClick={() => setFilter(f.id)}
                  className="relative rounded-md px-3 py-1 text-[13px] outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  {/* pill sits behind the label (z-0 vs z-10) so the text never disappears mid-slide */}
                  {active && <motion.span layoutId="filter-pill" className="absolute inset-0 z-0 rounded-md bg-accent" transition={{ type: "spring", stiffness: 260, damping: 30 }} />}
                  <span className={cn("relative z-10 flex items-center gap-1.5 transition-colors", active ? "text-foreground" : "text-muted-foreground")}>
                    {f.label}
                    <span className="num text-[11px] text-muted-foreground">{count}</span>
                  </span>
                </button>
              )
            })}
          </div>
          <div className="relative ml-auto w-64">
            <Search className="absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Filter by name" className="h-8 pl-8" aria-label="Filter by name" />
          </div>
        </div>

        <div className="panel overflow-hidden">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b text-left text-[11.5px] font-medium tracking-wide text-muted-foreground uppercase">
                <th className="w-8 py-2.5 pl-3" />
                <th className="py-2.5 pr-3 font-medium">Document</th>
                <th className="py-2.5 pr-3 font-medium">Status</th>
                <th className="py-2.5 pr-3 font-medium">Pipeline</th>
                <th className="py-2.5 pr-3 text-right font-medium">Tables</th>
                <th className="py-2.5 pr-3 text-right font-medium">Entities</th>
                <th className="py-2.5 pr-3 text-right font-medium">Flags</th>
                <th className="py-2.5 pr-3 text-right font-medium">Tokens</th>
                <th className="py-2.5 pr-3 text-right font-medium">Time</th>
                <th className="w-10 py-2.5 pr-3" />
              </tr>
            </thead>
            <tbody>
              {isLoading &&
                Array.from({ length: 6 }, (_, i) => (
                  <tr key={i} className="border-b last:border-0">
                    <td colSpan={10} className="px-3 py-3.5">
                      <Shimmer className="h-5" />
                    </td>
                  </tr>
                ))}
              {/* No exit animation and no layout animation: rows that leave a filter are removed at
                  once (no blank gap), rows that join it fade in. Polls re-render rows every 1.5 s. */}
              {rows.map((d) => (
                  <Fragment key={d.id}>
                    <motion.tr
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      transition={{ duration: 0.2, ease: "easeOut" }}
                      onClick={() => setExpanded(expanded === d.id ? null : d.id)}
                      aria-expanded={expanded === d.id}
                      className={cn("group cursor-pointer border-b transition-colors last:border-0 hover:bg-accent/50", expanded === d.id && "bg-accent/40")}
                    >
                      <td className="py-3 pl-3 align-middle">
                        <span className={cn("inline-flex text-muted-foreground transition-transform duration-200", expanded === d.id && "rotate-90")}>
                          <ChevronRight className="size-4" />
                        </span>
                      </td>
                      <td className="max-w-[320px] py-3 pr-3">
                        <div className="flex items-center gap-2.5">
                          <div className="grid size-8 shrink-0 place-items-center rounded-lg border bg-raised text-muted-foreground transition-transform group-hover:scale-105">
                            {d.mime.startsWith("image/") ? <FileImage className="size-4" /> : <FileText className="size-4" />}
                          </div>
                          <div className="min-w-0">
                            <div className="truncate font-medium" title={d.filename}>{d.filename}</div>
                            <div className="truncate text-xs text-muted-foreground">
                              {d.source.replaceAll("_", " ")} · {fmtAgo(d.created_at)}
                            </div>
                          </div>
                        </div>
                      </td>
                      <td className="py-3 pr-3">
                        <StatusPill doc={d} />
                      </td>
                      <td className="py-3 pr-3">
                        <Pipeline doc={d} />
                      </td>
                      <Num value={d.tables} />
                      <Num value={d.entities} />
                      <td className="py-3 pr-3 text-right">
                        {d.flags > 0 ? (
                          <span className="num inline-flex items-center gap-1 text-warn">
                            <AlertTriangle className="size-3.5" />
                            {d.flags}
                          </span>
                        ) : (
                          <span className="num text-muted-foreground/60">0</span>
                        )}
                      </td>
                      <td className="num py-3 pr-3 text-right whitespace-nowrap text-muted-foreground">{d.tokens ? fmtCompact(d.tokens) : "–"}</td>
                      <td className="num py-3 pr-3 text-right whitespace-nowrap text-muted-foreground">{d.ms ? fmtMs(d.ms) : "–"}</td>
                      <td className="py-3 pr-3" onClick={(e) => e.stopPropagation()}>
                        <RowMenu doc={d} onRetry={() => retry.mutate(d)} onDelete={() => setConfirmDelete(d)} />
                      </td>
                    </motion.tr>
                    <AnimatePresence initial={false}>
                      {expanded === d.id && (
                        <tr key="detail" className="border-b last:border-0">
                          <td colSpan={10} className="p-0">
                            {/* height auto with overflow hidden, both on open and on close */}
                            <motion.div
                              initial={{ height: 0, opacity: 0 }}
                              animate={{ height: "auto", opacity: 1 }}
                              exit={{ height: 0, opacity: 0 }}
                              transition={{ duration: 0.25, ease: "easeOut" }}
                              className="overflow-hidden"
                            >
                              <Detail doc={d} onRetry={() => retry.mutate(d)} retrying={retry.isPending} />
                            </motion.div>
                          </td>
                        </tr>
                      )}
                    </AnimatePresence>
                  </Fragment>
                ))}
              {!isLoading && rows.length === 0 && (
                <tr>
                  <td colSpan={10} className="py-14 text-center text-sm text-muted-foreground">
                    {error
                      ? `Cannot reach the API (${error.message}). Is it running on port 8010?`
                      : docs?.length
                        ? "No documents match this filter."
                        : "No documents yet. Drop a PDF or image above."}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <Dialog open={!!confirmDelete} onOpenChange={(o) => !o && setConfirmDelete(null)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Delete {confirmDelete?.filename}?</DialogTitle>
            <DialogDescription>
              This removes the document, its pages, tables, flags and vectors. It cannot be undone.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <DialogClose asChild>
              <Button variant="outline">Cancel</Button>
            </DialogClose>
            <Button
              variant="destructive"
              onClick={() => {
                if (confirmDelete) remove.mutate(confirmDelete)
                setConfirmDelete(null)
              }}
            >
              Delete
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}

function Num({ value }: { value: number }) {
  return <td className={cn("num py-3 pr-3 text-right whitespace-nowrap", !value && "text-muted-foreground/60")}>{fmtInt(value)}</td>
}

function StatusPill({ doc }: { doc: DocumentRow }) {
  const s = STATUS[doc.status]
  // Enter-only pop when the status changes (re-keyed); no exit, so nothing overlaps or shifts.
  return (
    <motion.span
      key={doc.status}
      initial={{ opacity: 0, scale: 0.9 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.2, ease: "easeOut" }}
      className={cn("inline-flex items-center gap-1.5 rounded-full border bg-raised px-2 py-0.5 text-xs font-medium", s.color)}
    >
      <StatusDot live={s.live} />
      <span className="text-foreground">{s.label}</span>
    </motion.span>
  )
}

function RowMenu({ doc, onRetry, onDelete }: { doc: DocumentRow; onRetry: () => void; onDelete: () => void }) {
  const navigate = useNavigate()
  const canRetry = doc.status === "failed" || doc.status === "partial" || doc.status === "paused"
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="ghost" size="icon-sm" aria-label={`Actions for ${doc.filename}`} className="opacity-60 group-hover:opacity-100">
          <MoreHorizontal />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-48">
        <DropdownMenuItem onSelect={() => navigate(`/ask?doc=${doc.id}`)}>
          <MessageSquareText /> Ask about this
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => window.open(api.fileUrl(doc), "_blank")}>
          <FileText /> Open file
        </DropdownMenuItem>
        {canRetry && (
          <DropdownMenuItem onSelect={onRetry}>
            <RotateCcw /> Retry failed pages
          </DropdownMenuItem>
        )}
        <DropdownMenuSeparator />
        <DropdownMenuItem variant="destructive" onSelect={onDelete}>
          <Trash2 /> Delete
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

/** Native drag-and-drop + file input; uploads each file and shows the result as a toast. */
function DropZone() {
  const input = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)
  const qc = useQueryClient()

  const send = async (files: FileList | null) => {
    for (const file of Array.from(files ?? [])) {
      const id = toast.loading(`Uploading ${file.name}`)
      try {
        const r = await api.upload(file)
        toast.success(r.duplicate ? `${file.name} is already in the library` : `${file.name} queued`, { id })
      } catch (e) {
        toast.error(`${file.name}: ${e instanceof Error ? e.message : e}`, { id })
      }
    }
    qc.invalidateQueries({ queryKey: ["documents"] })
  }

  return (
    <motion.div
      role="button"
      tabIndex={0}
      aria-label="Upload PDF or image files"
      onClick={() => input.current?.click()}
      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
      onDragOver={(e) => {
        e.preventDefault()
        setOver(true)
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault()
        setOver(false)
        send(e.dataTransfer.files)
      }}
      animate={{ scale: over ? 1.02 : 1 }}
      className={cn(
        "flex cursor-pointer items-center gap-3 rounded-xl border border-dashed px-4 py-2.5 text-sm transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring",
        over ? "border-brand bg-brand/10" : "hover:border-foreground/25 hover:bg-accent/40",
      )}
    >
      <motion.div animate={{ y: over ? -2 : 0 }} className={cn("grid size-8 place-items-center rounded-lg bg-raised", over ? "text-brand-text" : "text-muted-foreground")}>
        <UploadCloud className="size-4" />
      </motion.div>
      <div>
        <div className="font-medium">{over ? "Release to upload" : "Drop PDFs or images"}</div>
        <div className="text-xs text-muted-foreground">or click to browse · PDF, PNG, JPG up to 100 MB</div>
      </div>
      <input ref={input} type="file" multiple hidden accept=".pdf,.png,.jpg,.jpeg,application/pdf,image/png,image/jpeg" onChange={(e) => send(e.target.files)} />
    </motion.div>
  )
}

const PAGE_COLOR: Record<PageRow["status"], string> = {
  queued: "bg-muted",
  parsing: "bg-brand/50",
  embedding: "bg-brand",
  done: "bg-ok/70",
  failed: "bg-bad",
}

function Detail({ doc, onRetry, retrying }: { doc: DocumentRow; onRetry: () => void; retrying: boolean }) {
  const live = doc.status === "processing" || doc.status === "queued"
  const { data, isLoading } = useQuery({
    queryKey: ["document", doc.id],
    queryFn: () => api.getDocument(doc.id),
    refetchInterval: live ? 1500 : false,
  })
  const [table, setTable] = useState<string | null>(null)
  const navigate = useNavigate()

  return (
    <div className="grid gap-5 border-t bg-background/40 px-6 py-5 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
      <div className="flex flex-col gap-4">
        {doc.error && (
          <motion.div initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} className="flex items-start gap-3 rounded-lg border border-bad/30 bg-bad/8 p-3 text-sm">
            <AlertTriangle className="mt-0.5 size-4 shrink-0 text-bad" />
            <div className="min-w-0 flex-1">
              <div className="font-medium">{doc.status === "partial" ? "Some pages failed" : "Ingestion stopped"}</div>
              <p className="num mt-0.5 text-xs break-words text-muted-foreground">{doc.error}</p>
            </div>
            <Button size="sm" onClick={onRetry} disabled={retrying}>
              <RotateCcw className={cn(retrying && "animate-spin")} /> Retry
            </Button>
          </motion.div>
        )}
        <div>
          <div className="mb-2 flex items-center justify-between text-xs text-muted-foreground">
            <span className="font-medium tracking-wide uppercase">Pages</span>
            <span className="flex items-center gap-3">
              {(["done", "embedding", "parsing", "failed", "queued"] as const).map((s) => (
                <span key={s} className="flex items-center gap-1">
                  <span className={cn("size-2 rounded-[2px]", PAGE_COLOR[s])} />
                  {s}
                </span>
              ))}
            </span>
          </div>
          {isLoading || !data ? (
            // Same squares as the loaded map (page_count is known from the list), so the row
            // does not change height when the detail arrives.
            <div className="flex flex-wrap gap-[3px]">
              {Array.from({ length: doc.page_count ?? 1 }, (_, i) => (
                <div key={i} className="shimmer size-3 rounded-[3px]" />
              ))}
            </div>
          ) : (
            <div className="flex flex-wrap gap-[3px]">
              {data.pages.map((p) => {
                const working = p.status === "embedding" || p.status === "parsing"
                return (
                  <Tooltip key={p.page_no}>
                    <TooltipTrigger asChild>
                      <div className={cn("size-3 rounded-[3px] transition-colors duration-500", PAGE_COLOR[p.status], working && "page-pulse")} />
                    </TooltipTrigger>
                    <TooltipContent>
                      <span className="num">
                        Page {p.page_no} · {p.status}
                        {p.ms ? ` · ${fmtMs(p.ms)}` : ""}
                        {p.ocr_used ? " · OCR" : ""}
                        {p.attempts > 1 ? ` · ${p.attempts} attempts` : ""}
                      </span>
                      {p.last_error && <div className="max-w-64 text-xs opacity-80">{p.last_error}</div>}
                    </TooltipContent>
                  </Tooltip>
                )
              })}
            </div>
          )}
        </div>
        <div className="flex gap-2">
          <Button size="sm" variant="outline" onClick={() => navigate(`/ask?doc=${doc.id}`)} disabled={doc.pages_done === 0}>
            <MessageSquareText /> Ask about this document
          </Button>
        </div>
      </div>

      <Tabs defaultValue={doc.flags ? "flags" : "tables"} className="min-w-0">
        <TabsList>
          <TabsTrigger value="flags">
            Flags <span className="num ml-1 text-muted-foreground">{data?.flags.length ?? doc.flags}</span>
          </TabsTrigger>
          <TabsTrigger value="tables">
            Tables <span className="num ml-1 text-muted-foreground">{data?.tables.length ?? doc.tables}</span>
          </TabsTrigger>
          <TabsTrigger value="entities">
            Entities <span className="num ml-1 text-muted-foreground">{doc.entities}</span>
          </TabsTrigger>
        </TabsList>
        {/* fixed height: loading -> loaded never reflows the expanding row */}
        <div className="mt-3 h-56 overflow-y-auto pr-1">
          <TabsContent value="flags" className="flex flex-col gap-1.5">
            {data?.flags.length === 0 && <Empty text="No flags. Nothing was dropped or degraded." />}
            {data?.flags.map((f, i) => (
              <motion.div key={f.id} initial={{ opacity: 0, x: -6 }} animate={{ opacity: 1, x: 0, transition: { delay: i * 0.03 } }} className="flex items-start gap-3 rounded-lg border bg-surface px-3 py-2 text-sm">
                <span className="mt-0.5 rounded bg-warn/15 px-1.5 py-px font-mono text-[11px] text-warn">{f.kind}</span>
                <span className="flex-1 text-muted-foreground">{f.detail}</span>
                {f.page_no && <span className="num text-xs text-muted-foreground">p.{f.page_no}</span>}
              </motion.div>
            ))}
          </TabsContent>
          <TabsContent value="tables" className="flex flex-col gap-1.5">
            {data?.tables.length === 0 && <Empty text="No tables found yet." />}
            {data?.tables.map((t, i) => (
              <motion.button
                key={t.id}
                initial={{ opacity: 0, x: -6 }}
                animate={{ opacity: 1, x: 0, transition: { delay: Math.min(i * 0.02, 0.3) } }}
                onClick={() => setTable(t.id)}
                className="flex items-center gap-3 rounded-lg border bg-surface px-3 py-2 text-left text-sm transition-colors hover:border-foreground/20 hover:bg-accent/50"
              >
                <Table2 className="size-4 text-muted-foreground" />
                <span className="flex-1 truncate">{t.caption ?? "Untitled table"}</span>
                <span className="num text-xs text-muted-foreground">
                  {t.n_rows}×{t.n_cols} · p.{t.page_no}
                </span>
              </motion.button>
            ))}
          </TabsContent>
          <TabsContent value="entities">
            {data?.entities.length === 0 && <Empty text="No entities yet." />}
            <div className="flex flex-wrap gap-1.5">
              {data?.entities.map((e, i) => (
                <motion.span
                  key={e.id}
                  initial={{ opacity: 0, scale: 0.9 }}
                  animate={{ opacity: 1, scale: 1, transition: { delay: Math.min(i * 0.015, 0.4) } }}
                  className="inline-flex items-center gap-1.5 rounded-md border bg-surface px-2 py-1 text-xs"
                >
                  <span className="text-muted-foreground">{e.kind}</span>
                  <span className="max-w-60 truncate">{e.value}</span>
                  <span className="num text-muted-foreground">p.{e.page_no}</span>
                </motion.span>
              ))}
            </div>
          </TabsContent>
        </div>
      </Tabs>
      <TableDialog tableId={table} onClose={() => setTable(null)} />
    </div>
  )
}

function Empty({ text }: { text: string }) {
  return <p className="py-6 text-center text-sm text-muted-foreground">{text}</p>
}
