"""PostgreSQL backup and restore helper for VIGILIA operational maintenance."""

from __future__ import annotations

import argparse
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def backup_postgres(output_dir: Path) -> Path:
    """Create a timestamped pg_dump custom-format archive."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_file = output_dir / f"vigilia_postgres_{ts}.dump"

    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    db = os.environ.get("POSTGRES_DB", "vigilia")
    user = os.environ.get("POSTGRES_USER", "vigilia")

    cmd = [
        "pg_dump",
        "-h",
        host,
        "-p",
        port,
        "-U",
        user,
        "-F",
        "c",
        "-f",
        str(out_file),
        db,
    ]
    subprocess.run(cmd, check=True)  # noqa: S603
    return out_file


def restore_postgres(dump_file: Path) -> None:
    """Restore a pg_dump custom-format archive into the configured database."""
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    db = os.environ.get("POSTGRES_DB", "vigilia")
    user = os.environ.get("POSTGRES_USER", "vigilia")

    cmd = [
        "pg_restore",
        "-h",
        host,
        "-p",
        port,
        "-U",
        user,
        "-d",
        db,
        "--clean",
        "--if-exists",
        str(dump_file),
    ]
    subprocess.run(cmd, check=True)  # noqa: S603


def main() -> None:
    parser = argparse.ArgumentParser(description="VIGILIA PostgreSQL backup/restore utility")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("backup")
    b.add_argument("--output-dir", type=Path, default=Path("backups"))
    r = sub.add_parser("restore")
    r.add_argument("--dump-file", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "backup":
        path = backup_postgres(args.output_dir)
        print(f"Backup written to {path}")
    else:
        restore_postgres(args.dump_file)
        print(f"Restored from {args.dump_file}")


if __name__ == "__main__":
    main()
