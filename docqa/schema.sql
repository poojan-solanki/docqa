-- Application schema. Loaded by Postgres on first start (docker-entrypoint-initdb.d)
-- and also applied idempotently by docqa.db.init_schema().
-- procrastinate and the LangGraph checkpointer create their own tables at startup.

-- One row per uploaded file.
CREATE TABLE IF NOT EXISTS documents (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    filename    text NOT NULL,
    sha256      text NOT NULL UNIQUE,          -- dedupe identical uploads
    mime        text NOT NULL,                 -- application/pdf | image/png | image/jpeg
    path        text NOT NULL,                 -- stored file under DATA_DIR
    source      text,                          -- 'upload' or dataset name (sec_10k, seaports, ...)
    page_count  int,
    status      text NOT NULL DEFAULT 'queued',-- queued|processing|done|partial|failed|paused
    stage       text,                          -- current stage label for the UI
    error       text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);

-- One row per page. This IS the ingestion checkpoint: retry re-queues pages that are not 'done'.
CREATE TABLE IF NOT EXISTS pages (
    doc_id      uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no     int  NOT NULL,                 -- 1-based
    status      text NOT NULL DEFAULT 'queued',-- queued|parsing|embedding|done|failed
    attempts    int  NOT NULL DEFAULT 0,
    last_error  text,
    width       real,                          -- page size in PDF points (or pixels for images)
    height      real,
    ocr_used    boolean NOT NULL DEFAULT false,
    char_count  int,
    ms          int,                           -- processing time for this page
    tokens      int NOT NULL DEFAULT 0,        -- LLM tokens spent on this page (vision fallback)
    updated_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (doc_id, page_no)
);

-- Source of truth for every retrievable unit. Qdrant holds the same ids + vectors.
CREATE TABLE IF NOT EXISTS chunks (
    id           uuid PRIMARY KEY,
    doc_id       uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no      int  NOT NULL,                -- first page the chunk starts on
    chunk_type   text NOT NULL,                -- text|table|figure
    text         text NOT NULL,
    heading_path text,                         -- "Item 7 > Results of Operations"
    bboxes       jsonb NOT NULL DEFAULT '[]',  -- [{"page_no":3,"x0":.1,"y0":.2,"x1":.9,"y1":.4}] fractions, top-left origin
    table_id     uuid,                         -- set when chunk_type = 'table'
    created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chunks_doc_page ON chunks (doc_id, page_no);

-- Structured tables for exact numeric lookups (hybrid design: retrieve by chunk, read full table here).
CREATE TABLE IF NOT EXISTS extracted_tables (
    id             uuid PRIMARY KEY,
    doc_id         uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no        int  NOT NULL,
    caption        text,
    n_rows         int,
    n_cols         int,
    header         jsonb,                      -- list of column names
    rows           jsonb,                      -- list of lists (cell strings)
    markdown       text,
    bbox           jsonb,                      -- same format as chunks.bboxes item
    continued_from uuid REFERENCES extracted_tables(id) -- set when stitched across a page break
);

-- Simple entities shown in the library (section headings, figures, key-value items).
CREATE TABLE IF NOT EXISTS entities (
    id       bigserial PRIMARY KEY,
    doc_id   uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no  int,
    kind     text NOT NULL,                    -- heading|figure|key_value
    value    text NOT NULL
);

-- No silent data loss: everything suspicious is recorded here and shown in the UI.
CREATE TABLE IF NOT EXISTS flags (
    id          bigserial PRIMARY KEY,
    doc_id      uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no     int,
    kind        text NOT NULL,                 -- split_table|low_ocr|parse_error|empty_page|table_truncated|vision_fallback
    detail      text,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- Every LLM call (ingestion or query) for token / latency / failure tracking.
CREATE TABLE IF NOT EXISTS llm_calls (
    id                bigserial PRIMARY KEY,
    doc_id            uuid,
    query_id          uuid,
    purpose           text NOT NULL,           -- answer|verify_retry|vision_ocr|figure_caption|decompose
    provider          text NOT NULL,
    model             text NOT NULL,
    prompt_tokens     int,
    completion_tokens int,
    latency_ms        int,
    status            text NOT NULL,           -- ok|rate_limited|error|quota_exhausted
    error             text,
    created_at        timestamptz NOT NULL DEFAULT now()
);

-- Shared rate-limit counters across all worker processes (atomic upsert per window).
CREATE TABLE IF NOT EXISTS llm_usage (
    provider      text NOT NULL,
    model         text NOT NULL,
    window_kind   text NOT NULL,               -- minute|day
    window_start  timestamptz NOT NULL,
    requests      int NOT NULL DEFAULT 0,
    tokens        int NOT NULL DEFAULT 0,
    PRIMARY KEY (provider, model, window_kind, window_start)
);

-- Per-provider cooldown after 429s and daily exhaustion.
CREATE TABLE IF NOT EXISTS provider_state (
    provider        text PRIMARY KEY,
    cooldown_until  timestamptz,
    exhausted_until timestamptz,
    disabled        boolean NOT NULL DEFAULT false,
    note            text
);

-- One row per question asked.
CREATE TABLE IF NOT EXISTS queries (
    id                uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    question          text NOT NULL,
    doc_ids           uuid[],                  -- NULL = all documents
    strategy          text,                    -- retrieval strategy used
    answer            text,
    citations         jsonb,
    refused           boolean NOT NULL DEFAULT false,
    refusal_reason    text,
    retrieval_ms      int,
    total_ms          int,
    prompt_tokens     int NOT NULL DEFAULT 0,
    completion_tokens int NOT NULL DEFAULT 0,
    status            text NOT NULL DEFAULT 'running', -- running|done|failed
    error             text,
    created_at        timestamptz NOT NULL DEFAULT now()
);
