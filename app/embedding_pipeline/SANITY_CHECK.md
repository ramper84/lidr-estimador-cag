# Embedding sanity check

Model: `text-embedding-3-small` (1536 dims, default dimension).
Generated with `scripts/compare.py` (cosine computed by hand, stdlib only).

| Pair | Text A | Text B | Cosine | Expectation |
|------|--------|--------|--------|-------------|
| A — near | "OAuth 2.0 authentication backend with JWT tokens for fintech mobile app" | "Authorization service using JSON Web Tokens for a banking application" | **0.5957** | high (> 0.6) |
| B — unrelated | "OAuth 2.0 authentication backend with JWT tokens for fintech mobile app" | "Database migration from MySQL to PostgreSQL with zero downtime" | **0.1920** | low (< 0.4) |
| C — generic | "Backend services" | "API development" | **0.5407** | no fixed expectation |

## Commentary

Pair B behaves as expected: two genuinely unrelated engineering topics (auth vs. database
migration) land at 0.19, comfortably under the 0.4 low-similarity bar — the embeddings clearly
separate the two concepts.

Pair A is the borderline case: both texts describe the same concept (token-based auth for
banking) but share almost no surface vocabulary ("OAuth/JWT/fintech" vs. "Authorization/JSON Web
Tokens/banking"). At 0.5957 it lands just *under* the 0.6 orientative threshold despite being
semantically equivalent — a reminder that this threshold is a rule of thumb, not a guarantee, and
is sensitive to phrasing more than to meaning.

The real surprise is Pair C: two short, generic, unrelated-in-intent phrases ("Backend services"
vs. "API development") score 0.5407 — almost as high as the genuinely-equivalent Pair A. Short,
low-content text carries little discriminating signal, so two vague phrases from the same general
domain look deceptively close. This is exactly the failure mode our chunker's contextual header
(project summary + sector + year + main technology, prepended to every component before
embedding — see `chunker.py`) is meant to guard against: without it, thin budget-component
descriptions would risk collapsing into this same fuzzy "generic backend" region of the embedding
space. Worth discussing live alongside other chunking strategies.
