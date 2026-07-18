"""Embedding pipeline (Session 7) — chunk historical budget JSON and embed with OpenAI.

No persistence yet (that's Session 8, pgvector). Vectors are generated in
memory and returned over HTTP by POST /embeddings/ingest.
"""
