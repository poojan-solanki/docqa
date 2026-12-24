/**
 * In-memory stand-in for the API so the UI (and its motion) can be reviewed without the backend.
 * Ingestion is simulated from wall-clock time: processing documents gain pages every second,
 * one fails mid-way and resumes from the failed page on Retry. Answers stream word by word.
 * Files are real samples from ../resources, served by the dev-only /mock-files middleware.
 */
import type {
  AskEvent, Citation, DocumentDetail, DocumentRow, EntityRow, FlagRow, Metrics, PageRow,
  ProviderRow, QueryRow, TableFull, TableRef,
} from "./api"

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
const ago = (min: number) => new Date(Date.now() - min * 60_000).toISOString()
const uid = () => crypto.randomUUID()

interface MockDoc extends DocumentRow {
  file: string // path under resources/
  // live simulation: pages/second, wall time the run started, pages already done at that time
  pps?: number
  startedAt?: number
  startPage?: number
  failAt?: number // page that fails (once) during the run
  finalizingSince?: number
  startsIn?: number // queued doc starts after this many ms
}

let seq = 0
function doc(filename: string, file: string, page_count: number, extra: Partial<MockDoc>): MockDoc {
  const done = extra.status === "done" || extra.status === "partial"
  return {
    id: `doc-${++seq}`,
    filename,
    file,
    mime: filename.endsWith(".png") ? "image/png" : "application/pdf",
    source: file.split("/")[0],
    status: "done",
    stage: done ? "done" : null,
    page_count,
    pages_done: done ? page_count - (extra.pages_failed ?? 0) : 0,
    pages_failed: 0,
    tables: 0,
    entities: 0,
    flags: 0,
    tokens: 0,
    ms: done ? page_count * 1400 : 0,
    error: null,
    created_at: ago(120 - seq * 7),
    ...extra,
  }
}

const SEC = "sec_edgar_10k/pdfs/"
const now = Date.now()
const docs: MockDoc[] = [
  doc("rag_2005.11401.pdf", "research_papers/rag_2005.11401.pdf", 19, { tables: 6, entities: 58, flags: 1, tokens: 2_150 }),
  doc("apple_inc_2022-10-28_10k.pdf", SEC + "apple_inc_2022-10-28_10k.pdf", 80, { tables: 41, entities: 212, flags: 2, tokens: 4_230 }),
  doc("pubtabnet_1911.10683.pdf", "research_papers/pubtabnet_1911.10683.pdf", 11, { tables: 4, entities: 37, tokens: 980 }),
  doc("mopsw_annual_report_2024_25_en.pdf", "india_seaports_pdfs/mopsw_annual_report_2024_25_en.pdf", 176, {
    status: "partial", pages_failed: 2, tables: 63, entities: 410, flags: 9, tokens: 18_420,
    error: "2 pages failed after 3 attempts (Docling conversion timed out after 120 s)",
  }),
  doc("vpa_scanned_document_21.pdf", "india_seaports_pdfs/vpa_scanned_document_21.pdf", 1, { entities: 6, flags: 2, tokens: 1_310 }),
  doc("docvqa_000_val_5.png", "docvqa/images/docvqa_000_val_5.png", 1, { entities: 11, tokens: 640 }),
  doc("pubtabnet_000_613565.png", "pubtabnet/images/pubtabnet_000_613565.png", 1, { tables: 1, entities: 2 }),
  doc("vpa_final_valuation_report.pdf", "india_seaports_pdfs/vpa_final_valuation_report.pdf", 92, {
    status: "failed", stage: "page 47 failed", pages_done: 46, ms: 46 * 1400, pages_failed: 1, tables: 18, entities: 96, flags: 14,
    tokens: 6_880, error: "Page 47: CUDA out of memory in TableFormer (attempt 3/3). Retry resumes from page 47.",
    failAt: undefined,
  }),
  doc("microsoft_corp_2022-07-28_10k.pdf", SEC + "microsoft_corp_2022-07-28_10k.pdf", 96, {
    status: "processing", pps: 1.1, startedAt: now, startPage: 31, tables: 14, entities: 70, ms: 31 * 1350,
  }),
  doc("mopsw_major_ports_cargo_nov_2026.pdf", "india_seaports_pdfs/mopsw_major_ports_cargo_nov_2026.pdf", 10, {
    status: "processing", pps: 0.45, startedAt: now, startPage: 0,
  }),
  doc("pfizer_inc_2022-02-24_10k.pdf", SEC + "pfizer_inc_2022-02-24_10k.pdf", 64, {
    status: "processing", pps: 1.6, startedAt: now, startPage: 9, failAt: 27, tables: 3, entities: 18, ms: 9 * 1350,
  }),
  doc("alphabet_inc_2022-02-02_10k.pdf", SEC + "alphabet_inc_2022-02-02_10k.pdf", 88, {
    status: "queued", stage: "queued", startsIn: 9_000, created_at: ago(0.2),
  }),
]
const queuedAt = now

// Advance every simulated run to "now". Mutates the store so transitions stick.
function advance() {
  const t = Date.now()
  for (const d of docs) {
    if (d.status === "queued" && d.startsIn && t - queuedAt > d.startsIn) {
      Object.assign(d, { status: "processing", pps: 1.3, startedAt: t, startPage: 0, startsIn: undefined })
    }
    if (d.status !== "processing" || !d.pps || !d.startedAt) continue
    const total = d.page_count ?? 1
    const done = Math.min(total, (d.startPage ?? 0) + Math.floor(((t - d.startedAt) / 1000) * d.pps))
    const gained = done - d.pages_done
    if (gained > 0) {
      d.tables += Math.round(gained * 0.4)
      d.entities += gained * 3
      d.ms += gained * 1350
      if (Math.random() < 0.08) d.flags += 1
    }
    d.pages_done = done
    d.stage = `${done}/${total} pages done`
    if (d.failAt && done >= d.failAt - 1) {
      Object.assign(d, {
        status: "failed", pages_done: d.failAt - 1, pages_failed: 1, stage: `page ${d.failAt} failed`,
        error: `Page ${d.failAt}: pypdfium2 could not render the page (corrupt object stream), attempt 3/3.`,
      })
      continue
    }
    if (done >= total) {
      d.finalizingSince ??= t
      d.stage = "finalizing"
      if (t - d.finalizingSince > 2500) Object.assign(d, { status: "done", stage: "done", pps: undefined })
    }
  }
}

const clone = <T,>(x: T): T => structuredClone(x)
const view = (d: MockDoc): DocumentRow => {
  const { file: _f, pps: _p, startedAt: _s, startPage: _sp, failAt: _fa, finalizingSince: _fs, startsIn: _si, ...row } = d
  return clone(row)
}

export async function listDocuments(): Promise<DocumentRow[]> {
  await sleep(250)
  advance()
  return [...docs].sort((a, b) => b.created_at.localeCompare(a.created_at)).map(view)
}

const FLAG_TEXT: Record<string, string> = {
  split_table: "Table continues from the previous page; stitched into one table.",
  low_ocr: "Only 41 characters extracted; page looks scanned.",
  vision_fallback: "Low-text page re-read with vision OCR (groq / llama-4-scout).",
  parse_error: "Docling conversion timed out after 120 s.",
  table_truncated: "Table has 212 rows; prompt receives the first 80.",
  empty_page: "Blank page (no text, tables or figures).",
}

export async function getDocument(id: string): Promise<DocumentDetail> {
  await sleep(350)
  advance()
  const d = docs.find((x) => x.id === id)
  if (!d) throw new Error("document not found")
  const total = d.page_count ?? 1
  const failedPages = new Set<number>()
  if (d.pages_failed) {
    if (d.status === "failed") failedPages.add(d.pages_done + 1)
    else for (let i = 0; i < d.pages_failed; i++) failedPages.add(Math.round(total * (0.3 + i * 0.4)))
  }
  const running = d.status === "processing"
  const pages: PageRow[] = Array.from({ length: total }, (_, i) => {
    const page_no = i + 1
    const failed = failedPages.has(page_no)
    const doneIdx = d.pages_done
    let status: PageRow["status"] = page_no <= doneIdx ? "done" : "queued"
    if (failed) status = "failed"
    else if (d.status === "done" || d.status === "partial") status = "done"
    else if (running && page_no === doneIdx + 1) status = "embedding"
    else if (running && page_no === doneIdx + 2) status = "parsing"
    return {
      page_no, status, attempts: failed ? 3 : status === "done" ? 1 : 0,
      last_error: failed ? (d.error ?? "failed") : null,
      ocr_used: d.source !== "sec_edgar_10k" && page_no % 9 === 0,
      char_count: status === "done" ? 1800 + ((page_no * 377) % 2400) : null,
      ms: status === "done" ? 900 + ((page_no * 131) % 900) : null,
    }
  })
  const kinds = ["split_table", "low_ocr", "vision_fallback", "table_truncated", "empty_page", "parse_error"]
  const flags: FlagRow[] = Array.from({ length: d.flags }, (_, i) => {
    const kind = d.id === "doc-5" ? ["low_ocr", "vision_fallback"][i] : kinds[i % (failedPages.size ? 6 : 5)]
    return { id: i + 1, page_no: Math.min(total, 3 + i * 7), kind, detail: FLAG_TEXT[kind] }
  })
  const tables: TableRef[] =
    d.id === "doc-1"
      ? [RAG_TABLE, ...Array.from({ length: d.tables - 1 }, (_, i) => ({
          id: `tbl-${d.id}-${i}`, page_no: 6 + i * 2, caption: `Table ${i + 2}`, n_rows: 4 + i, n_cols: 5,
        }))]
      : Array.from({ length: Math.min(d.tables, 60) }, (_, i) => ({
          id: `tbl-${d.id}-${i}`, page_no: Math.min(total, 2 + i * 2), caption: TABLE_CAPTIONS[i % TABLE_CAPTIONS.length],
          n_rows: 6 + ((i * 7) % 30), n_cols: 3 + (i % 5),
        }))
  const entities: EntityRow[] = Array.from({ length: Math.min(d.entities, 40) }, (_, i) => ({
    id: i, page_no: 1 + (i % total), kind: ["heading", "key_value", "figure"][i % 3], value: ENTITY_VALUES[i % ENTITY_VALUES.length],
  }))
  return { ...view(d), pages, flags, tables, entities }
}

const TABLE_CAPTIONS = [
  "Consolidated Statements of Operations", "Net sales by category", "Segment operating income",
  "Cargo traffic handled at major ports (000 tonnes)", "Quarterly financial data", "Share repurchases",
]
const ENTITY_VALUES = [
  "Item 7. Management's Discussion and Analysis", "Fiscal year: 2022", "Figure 1: RAG overview",
  "Total net sales: $394,328M", "Item 1A. Risk Factors", "Deendayal Port", "Commission file number: 001-36743",
  "Figure 3: retrieval collapse", "Research and development: $26,251M", "Paradip Port",
]

export async function retry(id: string) {
  await sleep(300)
  const d = docs.find((x) => x.id === id)!
  const requeued = (d.page_count ?? 1) - d.pages_done
  // Resume from the failed page: pages_done is kept, only the rest is queued again.
  Object.assign(d, {
    status: "processing", error: null, pages_failed: 0, stage: "retry queued",
    pps: 1.4, startedAt: Date.now(), startPage: d.pages_done, failAt: undefined, finalizingSince: undefined,
  })
  return { requeued }
}

export async function remove(id: string) {
  await sleep(200)
  docs.splice(docs.findIndex((x) => x.id === id), 1)
}

export async function upload(file: File) {
  await sleep(600)
  const dup = docs.find((d) => d.filename === file.name)
  if (dup) return { id: dup.id, duplicate: true }
  const pages = file.type.startsWith("image/") ? 1 : 12 + Math.floor(Math.random() * 30)
  const d = doc(file.name, "research_papers/rag_2005.11401.pdf", pages, {
    status: "processing", source: "upload", created_at: new Date().toISOString(), pps: 1.5, startedAt: Date.now(), startPage: 0,
  })
  docs.push(d)
  return { id: d.id, duplicate: false }
}

export const fileUrl = (id: string) => `/mock-files/${docs.find((d) => d.id === id)?.file ?? ""}`

// ---------------------------------------------------------------- tables

const RAG_TABLE: TableRef = { id: "tbl-rag-1", page_no: 6, caption: "Table 1: Open-Domain QA Test Scores", n_rows: 6, n_cols: 5 }

export async function getTable(id: string): Promise<TableFull> {
  await sleep(300)
  if (id === RAG_TABLE.id) {
    return {
      ...RAG_TABLE, doc_id: "doc-1",
      header: ["Model", "NQ", "TQA", "WQ", "CT"],
      rows: [
        ["T5-11B (closed book)", "34.5", "- / 50.1", "37.4", "-"],
        ["T5-11B+SSM (closed book)", "36.6", "- / 60.5", "44.7", "-"],
        ["REALM (open book)", "40.4", "- / -", "40.7", "46.8"],
        ["DPR (open book)", "41.5", "57.9 / -", "41.1", "50.6"],
        ["RAG-Token", "44.1", "55.2 / 66.1", "45.5", "50.0"],
        ["RAG-Seq.", "44.5", "56.8 / 68.0", "45.2", "52.2"],
      ],
      markdown: "",
      bbox: { page_no: 6, x0: 0.176, y0: 0.095, x1: 0.494, y1: 0.266 },
    }
  }
  return {
    id, page_no: 4, caption: "Consolidated Statements of Operations", n_rows: 4, n_cols: 4, doc_id: "doc-2",
    header: ["(in millions)", "2022", "2021", "2020"],
    rows: [["Net sales", "394,328", "365,817", "274,515"], ["Cost of sales", "223,546", "212,981", "169,559"],
      ["Research and development", "26,251", "21,914", "18,752"], ["Operating income", "119,437", "108,949", "66,288"]],
    markdown: "", bbox: { page_no: 4, x0: 0.1, y0: 0.2, x1: 0.9, y1: 0.5 },
  }
}

// ---------------------------------------------------------------- ask

const RAG = { doc_id: "doc-1", doc_name: "rag_2005.11401.pdf" }
const CANNED: { match: RegExp; answer: string; citations: Omit<Citation, "n">[] }[] = [
  {
    match: /score|nq|natural questions|exact|table|benchmark|accuracy/i,
    answer:
      "On Natural Questions, RAG-Sequence scores 44.5 exact match and RAG-Token 44.1, ahead of DPR at 41.5 and REALM at 40.4 [1]. " +
      "The paper attributes this to combining closed-book generation with open-book retrieval, without salient span masking pre-training [2].",
    citations: [
      { ...RAG, chunk_id: uid(), page_no: 6, kind: "table", table_id: "tbl-rag-1", snippet: "Table 1: Open-Domain QA Test Scores. RAG-Seq. 44.5 | RAG-Token 44.1 | DPR 41.5",
        bboxes: [{ page_no: 6, x0: 0.176, y0: 0.095, x1: 0.494, y1: 0.266 }] },
      { ...RAG, chunk_id: uid(), page_no: 5, kind: "text", table_id: null,
        snippet: "RAG combines the generation flexibility of the \"closed-book\" (parametric only) approaches and the performance of \"open-book\" retrieval-based approaches.",
        bboxes: [{ page_no: 5, x0: 0.176, y0: 0.736, x1: 0.824, y1: 0.808 }] },
    ],
  },
  {
    match: /.*/,
    answer:
      "RAG pairs a parametric memory, a pre-trained seq2seq model, with a non-parametric memory: a dense vector index of Wikipedia read by a neural retriever [1]. " +
      "The retriever is a DPR bi-encoder with BERT-base document and query encoders [2], and the generator is BART-large with 400M parameters [3]. " +
      "Two variants differ in how they marginalise: RAG-Sequence uses one document for the whole answer, while RAG-Token can use a different document per token [4].",
    citations: [
      { ...RAG, chunk_id: uid(), page_no: 1, kind: "text", table_id: null,
        snippet: "We introduce RAG models where the parametric memory is a pre-trained seq2seq model and the non-parametric memory is a dense vector index of Wikipedia",
        bboxes: [{ page_no: 1, x0: 0.232, y0: 0.566, x1: 0.77, y1: 0.61 }] },
      { ...RAG, chunk_id: uid(), page_no: 3, kind: "text", table_id: null,
        snippet: "The retrieval component pη(z|x) is based on DPR. DPR follows a bi-encoder architecture",
        bboxes: [{ page_no: 3, x0: 0.174, y0: 0.55, x1: 0.826, y1: 0.717 }] },
      { ...RAG, chunk_id: uid(), page_no: 3, kind: "text", table_id: null,
        snippet: "We use BART-large, a pre-trained seq2seq transformer with 400M parameters.",
        bboxes: [{ page_no: 3, x0: 0.174, y0: 0.731, x1: 0.826, y1: 0.842 }] },
      { ...RAG, chunk_id: uid(), page_no: 3, kind: "text", table_id: null,
        snippet: "The RAG-Sequence model uses the same retrieved document to generate the complete sequence. In the RAG-Token model we can draw a different latent document for each target token",
        bboxes: [
          { page_no: 3, x0: 0.174, y0: 0.248, x1: 0.826, y1: 0.319 },
          { page_no: 3, x0: 0.174, y0: 0.377, x1: 0.826, y1: 0.449 },
        ] },
    ],
  },
]
const TRAP = /revenue in 2025|weather|ceo|salary|stock price|forecast|tomorrow|bitcoin/i

const queries: QueryRow[] = Array.from({ length: 24 }, (_, i) => {
  const total = 1800 + ((i * 937) % 4200)
  return {
    id: `q-${i}`, question: ["What retriever does RAG use?", "Apple R&D spend in 2022?", "Cargo at Paradip in Nov 2026?", "Who is the CEO's spouse?"][i % 4],
    refused: i % 4 === 3, retrieval_ms: 180 + ((i * 53) % 320), total_ms: total, prompt_tokens: 2400 + ((i * 211) % 1800),
    completion_tokens: 180 + ((i * 37) % 260), status: "done", provider: ["groq", "cerebras", "gemini"][i % 3],
    model: ["llama-3.3-70b", "qwen-3-235b", "gemini-2.5-flash"][i % 3], created_at: ago(240 - i * 9),
  }
})

const providers: ProviderRow[] = [
  { provider: "groq", requests_today: 212, tokens_today: 418_220, failures_today: 3, cooldown_until: null, exhausted_until: null },
  { provider: "cerebras", requests_today: 96, tokens_today: 301_400, failures_today: 7, cooldown_until: new Date(now + 45_000).toISOString(), exhausted_until: null },
  { provider: "gemini", requests_today: 61, tokens_today: 120_880, failures_today: 0, cooldown_until: null, exhausted_until: null },
  { provider: "openrouter", requests_today: 50, tokens_today: 88_100, failures_today: 12, cooldown_until: null, exhausted_until: new Date(now + 9 * 3600_000).toISOString() },
]

/** Simulated SSE stream: status -> tokens (draft) -> verifying -> final. */
export async function* ask(question: string, signal: AbortSignal, threadId?: string): AsyncGenerator<AskEvent> {
  const started = Date.now()
  yield { event: "status", data: { stage: "retrieving" } }
  await sleep(900)
  const refused = TRAP.test(question)
  const canned = CANNED.find((c) => c.match.test(question))!
  yield { event: "status", data: { stage: "answering" } }
  await sleep(350)
  if (!refused) {
    // stream the draft in 1-3 word pieces, like real token deltas
    const words = canned.answer.split(/(?<= )/)
    for (let i = 0; i < words.length; ) {
      if (signal.aborted) return
      const n = 1 + Math.floor(Math.random() * 3)
      yield { event: "token", data: { text: words.slice(i, i + n).join("") } }
      i += n
      await sleep(30 + Math.random() * 45)
    }
    yield { event: "status", data: { stage: "verifying" } }
    await sleep(700)
  }
  const total_ms = Date.now() - started
  const usage = { prompt_tokens: 3120, completion_tokens: refused ? 40 : 164, retrieval_ms: 412, total_ms, provider: "groq", model: "llama-3.3-70b-versatile" }
  providers[0].requests_today += 1
  providers[0].tokens_today += usage.prompt_tokens + usage.completion_tokens
  const query_id = uid()
  const thread_id = threadId ?? uid()
  queries.push({ id: query_id, question, refused, retrieval_ms: 412, total_ms, prompt_tokens: 3120, completion_tokens: usage.completion_tokens,
    status: "done", provider: "groq", model: usage.model, created_at: new Date().toISOString() })
  yield {
    event: "final",
    data: refused
      ? { query_id, thread_id, answer: "", refused: true, citations: [], usage,
          reason: "None of the retrieved passages state this. The closest evidence (reranker score 0.08) was about unrelated figures, so no answer is given." }
      : { query_id, thread_id, answer: canned.answer, refused: false, reason: null, usage,
          citations: canned.citations.map((c, i) => ({ ...c, n: i + 1 })) },
  }
}

export async function metrics(): Promise<Metrics> {
  await sleep(300)
  advance()
  const rows = docs.map(view)
  const sum = (f: (d: DocumentRow) => number) => rows.reduce((a, d) => a + f(d), 0)
  return {
    totals: {
      documents: rows.length, pages: sum((d) => d.page_count ?? 0), pages_failed: sum((d) => d.pages_failed),
      flags: sum((d) => d.flags), tokens: providers.reduce((a, p) => a + p.tokens_today, 0), llm_failures: 22,
      queries: queries.length, refusals: queries.filter((q) => q.refused).length,
      avg_query_ms: Math.round(queries.reduce((a, q) => a + (q.total_ms ?? 0), 0) / queries.length),
    },
    per_document: rows,
    per_query: clone(queries).reverse(),
    providers: clone(providers),
  }
}
