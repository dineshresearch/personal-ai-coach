CREATE TABLE IF NOT EXISTS records (
    id      INTEGER PRIMARY KEY,
    kind    TEXT NOT NULL,
    date    TEXT NOT NULL,
    source  TEXT NOT NULL,
    payload TEXT NOT NULL,
    UNIQUE (kind, date, source, payload)
);
CREATE INDEX IF NOT EXISTS ix_records_date ON records(date);
CREATE INDEX IF NOT EXISTS ix_records_kind ON records(kind, date);

CREATE TABLE IF NOT EXISTS decisions (
    id          INTEGER PRIMARY KEY,
    date        TEXT NOT NULL,
    trace_id    TEXT NOT NULL,
    arm         TEXT NOT NULL DEFAULT 'full',
    model       TEXT NOT NULL,
    cost_usd    REAL NOT NULL DEFAULT 0,
    tokens_in   INTEGER NOT NULL DEFAULT 0,
    tokens_out  INTEGER NOT NULL DEFAULT 0,
    latency_ms  INTEGER NOT NULL DEFAULT 0,
    violations  TEXT NOT NULL DEFAULT '[]',
    payload     TEXT NOT NULL,
    UNIQUE (date, arm)
);
CREATE INDEX IF NOT EXISTS ix_decisions_date ON decisions(date);

CREATE TABLE IF NOT EXISTS cards (
    id        TEXT PRIMARY KEY,
    modality  TEXT NOT NULL,
    title     TEXT NOT NULL,
    body      TEXT NOT NULL,
    when_txt  TEXT NOT NULL DEFAULT '',
    never_txt TEXT NOT NULL DEFAULT '',
    tags      TEXT NOT NULL DEFAULT '{}'
);
CREATE VIRTUAL TABLE IF NOT EXISTS cards_fts USING fts5(
    id UNINDEXED, title, body, when_txt, never_txt, tags,
    tokenize = 'porter unicode61'
);

CREATE TABLE IF NOT EXISTS vectors (
    id     TEXT PRIMARY KEY,
    dim    INTEGER NOT NULL,
    vec    BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS cache (
    key         TEXT PRIMARY KEY,
    stage       TEXT NOT NULL,
    payload     TEXT NOT NULL,
    tokens_in   INTEGER NOT NULL DEFAULT 0,
    tokens_out  INTEGER NOT NULL DEFAULT 0,
    cost_usd    REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
