-- Safe to run on every open. Existing counters and retry deadlines must survive.
CREATE TABLE IF NOT EXISTS requests (
    day TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    count INTEGER NOT NULL,
    PRIMARY KEY (day, endpoint)
);

CREATE TABLE IF NOT EXISTS cooldown (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    retry_at REAL NOT NULL,
    reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS auto_pause (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    until_ts REAL NOT NULL
);
