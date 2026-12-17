CREATE TABLE IF NOT EXISTS riboo.v5_jobs (
 id CHAR(32) CHARACTER SET ascii PRIMARY KEY,
 owner_hash CHAR(64) CHARACTER SET ascii NOT NULL,
 product VARCHAR(32) NOT NULL, step_id VARCHAR(100) NOT NULL,
 status VARCHAR(16) NOT NULL, created BIGINT NOT NULL, expires BIGINT NOT NULL,
 attempts SMALLINT NOT NULL DEFAULT 0, lease CHAR(32) CHARACTER SET ascii,
 lease_end BIGINT DEFAULT 0, verdict VARCHAR(16), confidence DOUBLE,
 INDEX queue(status,created), INDEX expiry(expires), INDEX owner_jobs(owner_hash,created)
) ENGINE=InnoDB
