"""One-time explicit registration from a dedicated EC2 host."""
import getpass
import json
import os
import secrets
from pathlib import Path

from botocore.exceptions import ClientError

from service import CONFIG, DIGEST, db, fetch, rows, settings, storage, validate


def upload(client, obj, raw):
    validate(raw)
    try:
        client.put_object(**obj, Body=raw, ContentType="application/json",
                          ServerSideEncryption="AES256", IfNoneMatch="*")
    except ClientError as exc:
        if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
            raise
    fetch(client, obj)


def provision(cfg, records, admin, password):
    with db(cfg, admin, password) as conn, conn.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS riboo_guide_pilot (
            digest CHAR(64) NOT NULL, product VARCHAR(32) NOT NULL,
            ordinal_no SMALLINT UNSIGNED NOT NULL, step_id VARCHAR(100) NOT NULL,
            PRIMARY KEY (digest, product, ordinal_no)
        ) ENGINE=InnoDB""")
        cur.execute("SELECT COUNT(*) FROM riboo_guide_pilot WHERE digest=%s", (DIGEST,))
        if cur.fetchone()[0] == 0:
            cur.executemany("INSERT INTO riboo_guide_pilot VALUES (%s,%s,%s,%s)",
                            [(DIGEST, *r) for r in records])
            conn.commit()
        cur.execute("CREATE USER IF NOT EXISTS 'riboo_guide'@'%%' IDENTIFIED BY %s REQUIRE SSL",
                    (cfg["password"],))
        # Never grant access to an unrelated pre-existing account.
        with db(cfg, database=None):
            pass
        cur.execute("GRANT SELECT ON riboo.riboo_guide_pilot TO 'riboo_guide'@'%'")


def main():
    import grp
    os.umask(0o077)
    raw = Path(__file__).with_name("guide-library.json").read_bytes()
    records = rows(validate(raw))
    if not CONFIG.exists():
        cfg = dict(owner=input("AWS account ID: ").strip(), bucket=input("S3 bucket: ").strip(),
                   host=input("Seoul RDS endpoint: ").strip(), password=secrets.token_urlsafe(32)+"aA1!",
                   api_key=secrets.token_urlsafe(40))
        settings(cfg)
        with CONFIG.open("x") as out:
            json.dump(cfg, out)
        os.chown(CONFIG, 0, grp.getgrnam("riboo-pilot").gr_gid)
        CONFIG.chmod(0o640)
    cfg = settings()
    print("Target:", cfg["owner"], cfg["bucket"], cfg["host"])
    if input("Register guide JSON and 123 RDS rows? Type PUBLISH: ") != "PUBLISH":
        raise SystemExit("Cancelled")
    client, obj = storage(cfg)
    admin = input("RDS admin username: ").strip()
    password = getpass.getpass("RDS admin password (not saved): ")
    with db(cfg, admin, password):
        pass
    upload(client, obj, raw)
    provision(cfg, records, admin, password)
    print("Published. Start riboo-pilot.service and run smoke.sh.")


if __name__ == "__main__":
    main()
