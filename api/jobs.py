"""Persistent, single-queue retraining state for the API."""

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from uuid import uuid4


def now():
    return datetime.now(UTC).isoformat()


class Jobs:
    def __init__(self, path):
        self.path = path

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute(
                "CREATE TABLE IF NOT EXISTS jobs (job_id TEXT PRIMARY KEY, status TEXT NOT NULL, "
                "reason TEXT NOT NULL, requested_at TEXT NOT NULL, started_at TEXT, completed_at TEXT, result TEXT)"
            )
            db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS one_active_job ON jobs ((1)) "
                "WHERE status IN ('queued', 'running')"
            )
            yield db

    def enqueue(self, reason):
        job_id = uuid4().hex
        try:
            with self.connect() as db:
                db.execute("INSERT INTO jobs VALUES (?, 'queued', ?, ?, NULL, NULL, NULL)", (job_id, reason, now()))
        except sqlite3.IntegrityError:
            return None
        return self.get(job_id)

    def get(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["result"] = json.loads(result["result"]) if result["result"] else None
        return result

    def start(self, job_id):
        with self.connect() as db:
            db.execute("UPDATE jobs SET status='running', started_at=? WHERE job_id=?", (now(), job_id))

    def finish(self, job_id, status, result):
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET status=?, completed_at=?, result=? WHERE job_id=?",
                (status, now(), json.dumps(result), job_id),
            )

    def recover(self):
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET status='failed', completed_at=?, result=? WHERE status IN ('queued', 'running')",
                (now(), json.dumps({"detail": "The API restarted before evaluation finished."})),
            )
