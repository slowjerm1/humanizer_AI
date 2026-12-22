CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    mime TEXT,
    size INTEGER NOT NULL DEFAULT 0,
    format TEXT,
    text_path TEXT,
    created_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS writing_sessions (
    id TEXT PRIMARY KEY,
    document_id TEXT,
    mode TEXT NOT NULL,
    original_text TEXT NOT NULL,
    output_text TEXT NOT NULL,
    config TEXT NOT NULL,
    changes TEXT NOT NULL DEFAULT '[]',
    warnings TEXT NOT NULL DEFAULT '[]',
    duration_ms REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS writing_configurations (
    id TEXT PRIMARY KEY,
    session_id TEXT,
    name TEXT,
    config TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Accepted (AI draft -> human rewrite) pairs. Each row is a positive example
-- the user judged a good humanisation: the learned lexicon is built from them
-- and training/scripts/train_lora_writer.py fine-tunes a LoRA adapter on them.
CREATE TABLE IF NOT EXISTS accepted_pairs (
    id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    ai_text TEXT NOT NULL,
    human_text TEXT NOT NULL,
    ai_probability_before REAL,
    ai_probability_after REAL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detection_sessions (
    id TEXT PRIMARY KEY,
    report_id TEXT UNIQUE NOT NULL,
    score REAL NOT NULL,
    category TEXT NOT NULL,
    confidence TEXT,
    model_version TEXT,
    text_excerpt TEXT,
    report_path TEXT,
    report TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sentence_analysis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_id TEXT NOT NULL,
    sentence_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    score REAL,
    label TEXT,
    signals TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS comparison_results (
    id TEXT PRIMARY KEY,
    original_text TEXT NOT NULL,
    revised_text TEXT NOT NULL,
    result TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quality_reports (
    id TEXT PRIMARY KEY,
    session_id TEXT,
    report TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS custom_styles (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    config TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    kind TEXT NOT NULL,
    path TEXT,
    metrics TEXT NOT NULL DEFAULT '{}',
    -- Registry state: which version a name currently serves, and the stage it
    -- reached. Exactly one active version per name is enforced in the service.
    stage TEXT NOT NULL DEFAULT 'production',
    is_active INTEGER NOT NULL DEFAULT 0,
    artifact_hash TEXT,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

-- Versioned prompt templates. Exactly one row per name is active; the rest are
-- kept so a prompt change can be rolled back. The writer sends the active
-- template for its mode and records the version it used in the run trace.
CREATE TABLE IF NOT EXISTS prompts (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    content TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_model_versions_name ON model_versions(name);
CREATE INDEX IF NOT EXISTS idx_model_versions_active ON model_versions(name, is_active);
CREATE INDEX IF NOT EXISTS idx_prompts_name ON prompts(name, version DESC);

CREATE TABLE IF NOT EXISTS system_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    level TEXT NOT NULL,
    message TEXT NOT NULL,
    context TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_writing_sessions_created ON writing_sessions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_detection_sessions_created ON detection_sessions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_sentence_detection ON sentence_analysis(detection_id);
CREATE INDEX IF NOT EXISTS idx_comparison_created ON comparison_results(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_quality_session ON quality_reports(session_id);
CREATE INDEX IF NOT EXISTS idx_logs_created ON system_logs(created_at DESC);
CREATE TABLE IF NOT EXISTS cache_entries (
    namespace TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    path TEXT NOT NULL,
    size INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    last_accessed_at INTEGER NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (namespace, cache_key)
);

CREATE INDEX IF NOT EXISTS idx_documents_created ON documents(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_writing_sessions_document ON writing_sessions(document_id);
CREATE INDEX IF NOT EXISTS idx_cache_accessed ON cache_entries(last_accessed_at);
CREATE INDEX IF NOT EXISTS idx_cache_namespace ON cache_entries(namespace);

-- One row per writing/detection run: what actually happened, which engine
-- produced the output, whether a fallback occurred, and how long each phase
-- took. The raw input is never stored here (only its SHA-256 and length),
-- because the owning feature already persists the text where that is desired.
CREATE TABLE IF NOT EXISTS run_traces (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',
    mode TEXT,
    engine TEXT,
    provider TEXT,
    model TEXT,
    used_local_llm INTEGER NOT NULL DEFAULT 0,
    used_cloud_llm INTEGER NOT NULL DEFAULT 0,
    cached INTEGER NOT NULL DEFAULT 0,
    text_sha256 TEXT,
    text_chars INTEGER,
    duration_ms REAL,
    prompt_version TEXT,
    steps TEXT NOT NULL DEFAULT '[]',
    warnings TEXT NOT NULL DEFAULT '[]',
    error TEXT,
    extra TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_run_traces_created ON run_traces(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_run_traces_kind ON run_traces(kind);

-- Background work queue. A slow local/cloud rewrite is submitted as a job and
-- polled (or streamed) instead of holding one HTTP request open. Batch jobs run
-- many documents in sequence and report progress as each item finishes.
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    -- queued -> running -> done | failed, or cancelled | interrupted.
    status TEXT NOT NULL DEFAULT 'queued',
    payload TEXT NOT NULL DEFAULT '{}',
    result TEXT,
    error TEXT,
    total INTEGER NOT NULL DEFAULT 1,
    completed INTEGER NOT NULL DEFAULT 0,
    message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);

-- Retrieval passages. Each row is a chunk of an uploaded document with its
-- character span and embedding, so a search hit cites the exact text it came
-- from. Rows are rebuilt per document by the retrieval service, never edited.
CREATE TABLE IF NOT EXISTS document_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    heading TEXT,
    text TEXT NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset INTEGER NOT NULL,
    word_count INTEGER NOT NULL DEFAULT 0,
    embedding TEXT NOT NULL DEFAULT '[]',
    embedding_model TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_document ON document_chunks(document_id);

