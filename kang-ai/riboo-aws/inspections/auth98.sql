-- SQLite only. Applied at startup in the auth database. Never run on RDS.
CREATE TABLE IF NOT EXISTS devices (id TEXT PRIMARY KEY, expiry INTEGER, blocked INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, owner TEXT, expiry INTEGER);
CREATE TABLE IF NOT EXISTS rates (bucket TEXT PRIMARY KEY, count INTEGER, expiry INTEGER);
CREATE TABLE IF NOT EXISTS config (salt TEXT);
CREATE INDEX IF NOT EXISTS sessions_expiry ON sessions(expiry);
CREATE INDEX IF NOT EXISTS rates_expiry ON rates(expiry);
CREATE INDEX IF NOT EXISTS devices_expiry ON devices(expiry);
