CREATE TABLE runs (
    run_pk INTEGER PRIMARY KEY,
    receipt_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    measured_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('current', 'superseded', 'void', 'unscored')),
    publishable INTEGER NOT NULL CHECK (publishable IN (0, 1)),
    commit_id TEXT NOT NULL,
    protocol_id TEXT NOT NULL,
    stratum TEXT NOT NULL,
    boundary TEXT NOT NULL,
    source TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    context_json TEXT NOT NULL,
    document_json TEXT NOT NULL,
    UNIQUE (receipt_id, run_id)
);

CREATE INDEX runs_latest ON runs (receipt_id, status, publishable, measured_at DESC);

CREATE TABLE cases (
    run_pk INTEGER NOT NULL REFERENCES runs(run_pk) ON DELETE CASCADE,
    case_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    PRIMARY KEY (run_pk, case_id)
);

CREATE TABLE metrics (
    run_pk INTEGER NOT NULL REFERENCES runs(run_pk) ON DELETE CASCADE,
    case_id TEXT NOT NULL DEFAULT '',
    metric_id TEXT NOT NULL,
    unit TEXT NOT NULL,
    value REAL,
    role TEXT NOT NULL CHECK (role IN ('outcome', 'diagnostic', 'calibration')),
    publish INTEGER NOT NULL CHECK (publish IN (0, 1)),
    PRIMARY KEY (run_pk, case_id, metric_id)
);

CREATE INDEX metrics_lookup ON metrics (metric_id, role, publish, unit);

CREATE TABLE comparisons (
    run_pk INTEGER NOT NULL,
    case_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    framework TEXT NOT NULL,
    mode TEXT NOT NULL,
    precision TEXT NOT NULL,
    latency REAL NOT NULL,
    unit TEXT NOT NULL,
    publish INTEGER NOT NULL CHECK (publish IN (0, 1)),
    PRIMARY KEY (run_pk, case_id, position),
    FOREIGN KEY (run_pk, case_id) REFERENCES cases(run_pk, case_id) ON DELETE CASCADE
);

CREATE INDEX comparisons_lookup ON comparisons (framework, mode, precision, publish, unit);

