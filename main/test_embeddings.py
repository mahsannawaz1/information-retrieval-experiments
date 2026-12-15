"""Test the OpenAI embedding setup on a few documents.

Run from the project root (with the venv active):
    python test_embedding.py

Needs in .env:
    OPENAI_API_KEY=...
    EMBED_MODEL=text-embedding-3-small
    CORPUS_FILE=data/corpus.parquet
"""

import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import find_dotenv, load_dotenv
from openai import (
    APIConnectionError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

TEST_SIZE = 100
PRICE_PER_MILLION_TOKENS = 0.02  # text-embedding-3-small


def get_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        sys.exit(f"Missing '{name}' in .env")
    return value


def main() -> None:
    # ---------- Config ----------
    env_file = find_dotenv(usecwd=True)
    if not env_file:
        sys.exit(".env not found. Run this from the project root.")
    load_dotenv(env_file)
    project_root = Path(env_file).parent

    model = get_env("EMBED_MODEL")
    corpus_file = project_root / get_env("CORPUS_FILE")
    get_env("OPENAI_API_KEY")  # checks it exists, never prints it

    # ---------- Load the saved corpus ----------
    if not corpus_file.exists():
        sys.exit(f"{corpus_file} not found. Save the corpus first (Step 4).")

    corpus_df = pd.read_parquet(corpus_file)
    print("documents in file:", len(corpus_df))

    texts = corpus_df["embed_text"].head(TEST_SIZE).tolist()

    # ---------- Call the API ----------
    client = OpenAI()  # reads OPENAI_API_KEY from the environment

    try:
        resp = client.embeddings.create(model=model, input=texts)
    except AuthenticationError:
        sys.exit("Authentication failed: check OPENAI_API_KEY in .env")
    except RateLimitError as e:
        sys.exit(f"Rate limit or no credit: {e}")
    except APIConnectionError as e:
        sys.exit(f"Could not reach OpenAI (internet?): {e}")

    # ---------- Report ----------
    vectors = [d.embedding for d in resp.data]
    tokens = resp.usage.total_tokens

    print("model:", model)
    print("vectors:", len(vectors))
    print("dimensions:", len(vectors[0]))
    print("first 5 numbers of vector 1:", [round(x, 4) for x in vectors[0][:5]])
    print("tokens used:", tokens)
    print("cost: $", round(tokens / 1e6 * PRICE_PER_MILLION_TOKENS, 5))


if __name__ == "__main__":
    main()
