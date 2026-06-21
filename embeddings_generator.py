#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate embeddings/response_embeddings.npy for tse.py and baselines.py
=========================================================================
Encodes each row's parsed responses (the response_text column of
embeddings/combined_data.parquet) with sentence-transformers/all-MiniLM-L6-v2,
producing a single array of shape (n_rows, MAX_RESP, 384).

Row i of the output corresponds EXACTLY to row i of combined_data.parquet,
in the same order, with one entry per row -- including rows that later get
filtered out by a null label or too few responses. This matters because
tse.py and baselines.py both index into this array using the parquet's raw
row position (meta['emb_row'] = meta.index), not a position in some
filtered subset. Run this only AFTER combined_data.parquet is finalized --
if you regenerate/re-sort/add rows to the parquet afterward, you must
re-run this script too, or the row alignment breaks.

Rows with fewer than MAX_RESP parsed responses are zero-padded in the
remaining slots. Both downstream scripts detect padding via
`norm(embedding) > 1e-6`, so don't change this convention.

Install: pip install sentence-transformers torch pandas pyarrow numpy --break-system-packages
"""
import os
import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

META_PATH = os.path.join("embeddings", "combined_data.parquet")
OUT_PATH = os.path.join("embeddings", "response_embeddings.npy")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_RESP = 10
BATCH_SIZE = 64


def parse_responses(val) -> list:
    """Identical to the parser in baselines.py, so the embeddings line up
    with however that script will parse response_text at eval time."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    if isinstance(val, (list, np.ndarray)):
        return [str(x).strip() for x in val if pd.notna(x) and str(x).strip()]
    if isinstance(val, str):
        val = val.strip()
        if val.startswith('['):
            try:
                return [str(x).strip() for x in json.loads(val)
                        if pd.notna(x) and str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [val] if val else []
    return []


def main():
    if not os.path.exists(META_PATH):
        raise FileNotFoundError(f"Missing {META_PATH} -- generate it first.")

    meta = pd.read_parquet(META_PATH).reset_index(drop=True)
    n_rows = len(meta)
    print(f"Loaded {META_PATH}: {n_rows} rows")

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_NAME} on {device}...")
    model = SentenceTransformer(MODEL_NAME, device=device)
    dim = model.get_sentence_embedding_dimension()

    out = np.zeros((n_rows, MAX_RESP, dim), dtype=np.float32)

    # Flatten every (row, slot) -> text pair into one big list so the
    # encoder runs in efficient batches, then scatter results back into
    # their (row, slot) position. Far faster than encoding per-row.
    flat_texts, flat_positions = [], []
    rows_with_responses = set()
    for i, val in enumerate(meta["response_text"]):
        responses = parse_responses(val)[:MAX_RESP]
        for slot, text in enumerate(responses):
            flat_texts.append(text)
            flat_positions.append((i, slot))
            rows_with_responses.add(i)

    print(f"Encoding {len(flat_texts)} responses across {n_rows} rows "
          f"({n_rows - len(rows_with_responses)} rows have 0 responses)...")
    embeddings = model.encode(
        flat_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    for (i, slot), vec in zip(flat_positions, embeddings):
        out[i, slot] = vec

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    np.save(OUT_PATH, out)
    print(f"Wrote {OUT_PATH}: shape={out.shape}, dtype={out.dtype}")


if __name__ == "__main__":
    main()