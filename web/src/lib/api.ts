/**
 * Typed client for the docqa HTTP API (docs/PLAN.md "HTTP API"), proxied by Vite at /api.
 * With VITE_MOCK=1 every call is served by ./mock instead (loaded lazily, so the real build
 * never downloads it).
 */
export const MOCK = import.meta.env.VITE_MOCK === "1"

type MockModule = typeof import("./mock")
let mockModule: MockModule | null = null
export const loadMock = async () => (mockModule ??= await import("./mock"))

export type DocStatus = "queued" | "processing" | "done" | "partial" | "failed" | "paused"
export type PageStatus = "queued" | "parsing" | "embedding" | "done" | "failed"

export interface DocumentRow {
  id: string
  filename: string
  mime: string
  source: string
  status: DocStatus
  stage: string | null
  page_count: number | null
  pages_done: number
  pages_failed: number
  tables: number
  entities: number
  flags: number
  tokens: number
  ms: number
  error: string | null
  created_at: string
}

export interface PageRow {
  page_no: number
  status: PageStatus
  attempts: number
  last_error: string | null
  ocr_used: boolean
  char_count: number | null
  ms: number | null
}

export interface FlagRow {
  id: number
  page_no: number | null
  kind: string // split_table|low_ocr|parse_error|empty_page|table_truncated|vision_fallback
  detail: string | null
}

export interface TableRef {
  id: string
  page_no: number
  caption: string | null
  n_rows: number
  n_cols: number
}

export interface EntityRow {
  id: number
  page_no: number
  kind: string
  value: string
}

// The detail route replaces the list's counts with the actual rows.
export interface DocumentDetail extends Omit<DocumentRow, "flags" | "tables" | "entities"> {
  pages: PageRow[]
  flags: FlagRow[]
  tables: TableRef[]
  entities: EntityRow[]
}

export interface BBox {
  page_no: number
  x0: number
  y0: number
  x1: number
  y1: number
}

export interface TableFull extends TableRef {
  doc_id: string
  header: string[]
  rows: string[][]
  markdown: string
  bbox: BBox | null
}

export interface Citation {
  n: number
  chunk_id: string
  doc_id: string
  doc_name: string
  page_no: number
  bboxes: BBox[]
  kind: "text" | "table" | "figure"
  table_id: string | null
  snippet: string
}

export interface Usage {
  prompt_tokens: number
  completion_tokens: number
  retrieval_ms: number | null
  total_ms: number
  provider: string | null
  model: string | null
}

export interface FinalAnswer {
  query_id: string
  thread_id?: string // conversation id; send it with the next question to continue
  answer: string
  refused: boolean
  reason: string | null
  citations: Citation[]
  usage: Usage
}

export type AskEvent =
  | { event: "status"; data: { stage: "retrieving" | "answering" | "verifying" | "retrying" } }
  | { event: "token"; data: { text: string } }
  | { event: "final"; data: FinalAnswer }
  | { event: "error"; data: { message: string } }

export interface QueryRow {
  id: string
  question: string
  refused: boolean
  retrieval_ms: number | null
  total_ms: number | null
  prompt_tokens: number
  completion_tokens: number
  status: "running" | "done" | "failed"
  provider: string | null
  model: string | null
  created_at: string
}

export interface ProviderRow {
  provider: string
  requests_today: number
  tokens_today: number
  failures_today: number
  cooldown_until: string | null
  exhausted_until: string | null
}

export interface Metrics {
  totals: {
    documents: number
    pages: number
    pages_failed: number
    flags: number
    tokens: number
    llm_failures: number
    queries: number
    refusals: number
    avg_query_ms: number
  }
  per_document: DocumentRow[]
  per_query: QueryRow[]
  providers: ProviderRow[]
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init)
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    const detail = body?.detail
    // FastAPI sends a string for HTTPException and a list for validation errors
    throw new Error(typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : `${res.status} ${res.statusText}`)
  }
  return res.status === 204 ? (undefined as T) : res.json()
}

export const api = {
  listDocuments: async (): Promise<DocumentRow[]> => (MOCK ? (await loadMock()).listDocuments() : json("/documents")),
  getDocument: async (id: string): Promise<DocumentDetail> => (MOCK ? (await loadMock()).getDocument(id) : json(`/documents/${id}`)),
  retry: async (id: string): Promise<{ requeued: number }> =>
    MOCK ? (await loadMock()).retry(id) : json(`/documents/${id}/retry`, { method: "POST" }),
  remove: async (id: string): Promise<void> => (MOCK ? (await loadMock()).remove(id) : json(`/documents/${id}`, { method: "DELETE" })),
  upload: async (file: File): Promise<{ id: string; duplicate: boolean }> => {
    if (MOCK) return (await loadMock()).upload(file)
    const form = new FormData()
    form.append("file", file)
    return json("/documents", { method: "POST", body: form })
  },
  getTable: async (id: string): Promise<TableFull> => (MOCK ? (await loadMock()).getTable(id) : json(`/tables/${id}`)),
  metrics: async (): Promise<Metrics> => (MOCK ? (await loadMock()).metrics() : json("/metrics")),
  // sync: in mock mode the module is already loaded by the documents list that produced `doc`
  fileUrl: (doc: Pick<DocumentRow, "id">) => (MOCK ? (mockModule?.fileUrl(doc.id) ?? "") : `/api/documents/${doc.id}/file`),
}
