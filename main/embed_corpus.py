"""Embed the whole corpus with OpenAI and save every batch to disk.

Run from the project root (venv active):
    python embed_corpus.py

Safe to stop (Ctrl+C) and run again: finished batches are skipped.

Needs in .env:
    OPENAI_API_KEY=...
    EMBED_MODEL=text-embedding-3-small
    CORPUS_FILE=data/corpus.parquet
    EMBEDDINGS_DIR=data/embeddings
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import find_dotenv, load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)
from tqdm import tqdm

BATCH_SIZE = 256               # documents per API request
MAX_RETRIES = 8                # per batch
PRICE_PER_MILLION_TOKENS = 0.02
MAX_BUDGET_USD = 1.50          # refuse to start if the estimate is higher


def get_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        sys.exit(f"Missing '{name}' in .env")
    return value


def embed_batch(client: OpenAI, model: str, texts: list[str]):
    """Call the API with retries. Returns (array, tokens_used)."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.embeddings.create(model=model, input=texts)
            data = sorted(resp.data, key=lambda d: d.index)
            vectors = np.array([d.embedding for d in data], dtype=np.float32)
            return vectors, resp.usage.total_tokens
        except AuthenticationError:
            sys.exit("Authentication failed: check OPENAI_API_KEY in .env")
        except (RateLimitError, APIConnectionError, APIError) as e:
            if "insufficient_quota" in str(e):
                sys.exit(f"No credit left on the account: {e}")
            wait = min(2 ** attempt * 2, 60)
            tqdm.write(f"  {type(e).__name__}: waiting {wait}s (try {attempt + 1}/{MAX_RETRIES})")
            time.sleep(wait)
    sys.exit("Too many failures in a row. Run the script again later; progress is saved.")


def save_batch(path: Path, vectors: np.ndarray) -> None:
    """Write to a temp file first, so a crash never leaves a half-written batch."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, vectors)
    os.replace(tmp, path)


def main() -> None:
    # ---------- Config ----------
    env_file = find_dotenv(usecwd=True)
    if not env_file:
        sys.exit(".env not found. Run this from the project root.")
    load_dotenv(env_file)
    root = Path(env_file).parent

    model = get_env("EMBED_MODEL")
    corpus_file = root / get_env("CORPUS_FILE")
    out_dir = root / get_env("EMBEDDINGS_DIR")
    get_env("OPENAI_API_KEY")

    if not corpus_file.exists():
        sys.exit(f"{corpus_file} not found.")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- Load corpus ----------
    df = pd.read_parquet(corpus_file, columns=["embed_text", "tokens_sent"])
    total_docs = len(df)
    total_tokens = int(df["tokens_sent"].sum())
    estimate = total_tokens / 1e6 * PRICE_PER_MILLION_TOKENS
    n_batches = (total_docs + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"documents: {total_docs}   batches: {n_batches}")
    print(f"tokens to embed: {total_tokens}   estimated cost: ${estimate:.2f}")
    if estimate > MAX_BUDGET_USD:
        sys.exit(f"Estimate is above the ${MAX_BUDGET_USD} safety limit. Stopping.")

    # ---------- Embed ----------
    client = OpenAI(max_retries=0)  # we do our own retries
    texts = df["embed_text"].tolist()

    tokens_used = 0
    skipped = 0
    for b in tqdm(range(n_batches), desc="batches"):
        start = b * BATCH_SIZE
        path = out_dir / f"batch_{start:07d}.npy"
        if path.exists():
            skipped += 1
            continue

        batch_texts = texts[start:start + BATCH_SIZE]
        vectors, used = embed_batch(client, model, batch_texts)

        if vectors.shape != (len(batch_texts), vectors.shape[1]):
            sys.exit(f"Unexpected shape {vectors.shape} in batch at row {start}")

        save_batch(path, vectors)
        tokens_used += used

    # ---------- Report ----------
    files = sorted(out_dir.glob("batch_*.npy"))
    print()
    print("batches skipped (already done):", skipped)
    print("tokens used in this run:", tokens_used)
    print(f"cost of this run: ${tokens_used / 1e6 * PRICE_PER_MILLION_TOKENS:.3f}")
    print(f"batch files on disk: {len(files)} of {n_batches}")
    if len(files) == n_batches:
        print("DONE: all batches saved.")
    else:
        print("Not finished. Run the script again to continue.")


if __name__ == "__main__":
    main()