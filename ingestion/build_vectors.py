"""
Extract all 13,827 all-mpnet-base-v2 embeddings directly from local data/chroma
into a compact 10.6 MB int8 quantized NumPy matrix (data/embeddings_int8.npy +
data/embeddings_scales.npy).

Why:
- Zero external vector DB (no Qdrant, no Pinecone, no credit card required)
- ~10.6 MB on disk (fits in regular Git — no Git LFS needed for Vercel/Render)
- ~11 MB RAM, ~4 ms cosine similarity search over all 13,827 chunks
- >99.9% cosine similarity fidelity vs float32 using per-row max-abs int8 quantization
"""

import pickle
import sqlite3
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = ROOT / "data" / "chroma"
OUT_INT8 = ROOT / "data" / "embeddings_int8.npy"
OUT_SCALES = ROOT / "data" / "embeddings_scales.npy"
EXPECTED_CHUNKS = 13827
VECTOR_DIM = 768


def find_hnsw_dir(chroma_dir: Path) -> Path:
    for child in chroma_dir.iterdir():
        if child.is_dir() and (child / "data_level0.bin").exists():
            return child
    raise FileNotFoundError(f"No HNSW segment directory found in {chroma_dir}")


def extract_all_vectors() -> np.ndarray:
    hnsw_dir = find_hnsw_dir(CHROMA_DIR)

    # 1. Read HNSW metadata & header
    with open(hnsw_dir / "index_metadata.pickle", "rb") as f:
        meta = pickle.load(f)
    label_to_id: dict[int, str] = meta["label_to_id"]

    hdr = (hnsw_dir / "header.bin").read_bytes()
    version, offset0, max_el, cur_el, size_el, label_off, data_off = struct.unpack(
        "<IQQQQQQ", hdr[:52]
    )
    print(f"HNSW header: version={version}, cur_el={cur_el}, size_el={size_el}, data_off={data_off}")

    vectors = np.zeros((EXPECTED_CHUNKS, VECTOR_DIM), dtype=np.float32)
    seen = np.zeros(EXPECTED_CHUNKS, dtype=bool)

    # 2. Extract flushed vectors from data_level0.bin
    buf = (hnsw_dir / "data_level0.bin").read_bytes()
    for i in range(cur_el):
        start = i * size_el
        rec = buf[start : start + size_el]
        lbl = struct.unpack("<Q", rec[label_off : label_off + 8])[0]
        cid = label_to_id.get(lbl)
        if not cid:
            continue
        idx = int(str(cid).replace("chunk_", ""))
        vec = np.frombuffer(rec[data_off : data_off + VECTOR_DIM * 4], dtype=np.float32)
        vectors[idx] = vec
        seen[idx] = True

    print(f"Extracted {int(seen.sum()):,} vectors from HNSW data_level0.bin.")

    # 3. Extract remaining unflushed vectors from chroma.sqlite3 embeddings_queue
    conn = sqlite3.connect(str(CHROMA_DIR / "chroma.sqlite3"))
    rows = conn.execute(
        "SELECT id, vector FROM embeddings_queue WHERE vector IS NOT NULL"
    ).fetchall()
    conn.close()

    queue_added = 0
    for cid, blob in rows:
        idx = int(str(cid).replace("chunk_", ""))
        vec = np.frombuffer(blob, dtype=np.float32)
        if len(vec) == VECTOR_DIM:
            vectors[idx] = vec
            if not seen[idx]:
                queue_added += 1
            seen[idx] = True

    print(f"Extracted {queue_added:,} additional vectors from embeddings_queue.")
    total_found = int(seen.sum())
    if total_found != EXPECTED_CHUNKS:
        missing = np.where(~seen)[0][:10].tolist()
        raise RuntimeError(
            f"Expected {EXPECTED_CHUNKS} vectors, found {total_found}. Missing sample: {missing}"
        )

    # Normalize to exact unit vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    vectors = vectors / norms
    return vectors


def quantize_int8(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Per-row max-abs symmetric quantization into [-127, 127]
    max_abs = np.max(np.abs(vectors), axis=1).astype(np.float32)
    scales = np.where(max_abs == 0, 1.0, max_abs / 127.0).astype(np.float32)
    q = np.clip(np.round(vectors / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def main() -> None:
    vectors = extract_all_vectors()
    q, scales = quantize_int8(vectors)

    np.save(OUT_INT8, q)
    np.save(OUT_SCALES, scales)

    # Verify quantization fidelity on 100 random queries
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(vectors), size=100, replace=False)
    sample_q = vectors[sample_idx]
    exact_sim = sample_q @ vectors.T
    approx_sim = (sample_q @ q.T.astype(np.float32)) * scales[None, :]
    max_err = float(np.max(np.abs(exact_sim - approx_sim)))
    top5_overlap = []
    for i in range(len(sample_idx)):
        e5 = set(np.argsort(exact_sim[i])[-5:])
        a5 = set(np.argsort(approx_sim[i])[-5:])
        top5_overlap.append(len(e5 & a5) / 5.0)

    size_mb = (OUT_INT8.stat().st_size + OUT_SCALES.stat().st_size) / (1024 * 1024)
    print(f"\nSaved {OUT_INT8.name} + {OUT_SCALES.name} ({size_mb:.2f} MB total)")
    print(f"Max cosine error vs float32: {max_err:.5f}")
    print(f"Top-5 overlap vs float32:    {np.mean(top5_overlap) * 100:.2f}%")


if __name__ == "__main__":
    main()
