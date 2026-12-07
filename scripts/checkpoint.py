"""Online SQLite backup for local recovery while inference is still writing."""

import sqlite3
import fcntl
import sys
import os
from pathlib import Path


def backup(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".backup.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _copy_databases(source, dest)


def _copy_databases(source, dest):
    finished = any(
        p.read_text().strip() == "0"
        for p in (source.parent / "remote-logs").glob("stage_*.exit")
    )
    for db in sorted(source.glob("*.sqlite")):
        target = dest / db.name
        tmp = target.with_suffix(".partial")
        # After the worker exits, the closed main file is already a consistent snapshot.
        if finished and not any(
            Path(str(db) + ext).exists() for ext in ("-wal", "-journal")
        ):
            link = target.with_suffix(".link")
            link.unlink(missing_ok=True)
            try:
                os.link(db, link)
            except OSError:
                pass
            else:
                link.replace(target)
                print(db.name, flush=True)
                continue
        with (
            sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as src,
            sqlite3.connect(tmp) as out,
        ):
            src.backup(out, pages=1024, sleep=0.05)
        src.close()
        out.close()
        tmp.replace(target)
        print(db.name, flush=True)


if __name__ == "__main__":
    backup(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
