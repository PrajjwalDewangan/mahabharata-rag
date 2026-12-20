"""
Build a compact SQLite + FTS5 database from data/chunks.json.

Replaces in-memory rank_bm25 (~150 MB RAM, 3s startup, naive whitespace split)
with SQLite FTS5 (<5 MB RAM, <5ms startup, Porter stemming + punctuation stripping,
native BM25 ranking, Parva/Section structured lookup, and neighbor chunk expansion).
"""

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHUNKS_PATH = ROOT / "data" / "chunks.json"
DEFAULT_DB_PATH = ROOT / "data" / "mahabharata_fts.db"


def build_fts_db(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    print(f"Loading chunks from {chunks_path}...")
    with open(chunks_path, encoding="utf-8") as f:
        chunks = json.load(f)

    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    cur.execute("PRAGMA journal_mode = OFF;")
    cur.execute("PRAGMA synchronous = OFF;")

    cur.execute(
        """
        CREATE TABLE chunks (
            id              INTEGER PRIMARY KEY,
            parva_number    INTEGER NOT NULL,
            parva_name      TEXT NOT NULL,
            section_number  INTEGER NOT NULL,
            section_heading TEXT NOT NULL,
            chunk_index     INTEGER NOT NULL,
            text            TEXT NOT NULL
        );
        """
    )

    cur.execute(
        """
        CREATE INDEX idx_chunks_parva_sec_idx
        ON chunks (parva_number, section_number, chunk_index);
        """
    )

    cur.execute(
        """
        CREATE INDEX idx_chunks_parva_name
        ON chunks (parva_name);
        """
    )

    cur.execute(
        """
        CREATE TABLE parvas (
            parva_number   INTEGER PRIMARY KEY,
            parva_name     TEXT NOT NULL,
            section_count  INTEGER NOT NULL,
            chunk_count    INTEGER NOT NULL,
            word_count     INTEGER NOT NULL
        );
        """
    )

    # External-content FTS5 table avoids storing duplicate text (keeps DB compact)
    cur.execute(
        """
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            text,
            parva_name,
            section_heading,
            content='chunks',
            content_rowid='id',
            tokenize='porter unicode61 remove_diacritics 2'
        );
        """
    )

    print(f"Inserting {len(chunks):,} chunks...")
    rows = [
        (
            idx,
            int(c["parva_number"]),
            c["parva_name"],
            int(c["section_number"]),
            c.get("section_heading", ""),
            int(c["chunk_index"]),
            c["text"],
        )
        for idx, c in enumerate(chunks)
    ]

    cur.executemany(
        """
        INSERT INTO chunks (
            id, parva_number, parva_name, section_number,
            section_heading, chunk_index, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?);
        """,
        rows,
    )

    print("Populating FTS5 index...")
    cur.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild');")

    print("Computing Parva metadata summary...")
    parva_stats: dict[int, dict] = {}
    for c in chunks:
        pn = int(c["parva_number"])
        entry = parva_stats.setdefault(
            pn,
            {
                "parva_name": c["parva_name"],
                "sections": set(),
                "chunk_count": 0,
                "word_count": 0,
            },
        )
        entry["sections"].add(int(c["section_number"]))
        entry["chunk_count"] += 1
        entry["word_count"] += len(c["text"].split())

    for pn, stats in sorted(parva_stats.items()):
        cur.execute(
            """
            INSERT INTO parvas (parva_number, parva_name, section_count, chunk_count, word_count)
            VALUES (?, ?, ?, ?, ?);
            """,
            (
                pn,
                stats["parva_name"],
                len(stats["sections"]),
                stats["chunk_count"],
                stats["word_count"],
            ),
        )

    cur.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize');")
    conn.commit()
    cur.execute("VACUUM;")
    conn.close()

    size_mb = db_path.stat().st_size / (1024 * 1024)
    print(f"Done! Built {db_path} ({size_mb:.2f} MB) with {len(chunks):,} chunks across {len(parva_stats)} parvas.")


if __name__ == "__main__":
    build_fts_db()
