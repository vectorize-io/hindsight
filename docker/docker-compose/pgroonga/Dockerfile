# PostgreSQL with pgvector and pgroonga extensions.
#
# pgroonga is a multilingual full-text search extension built on Groonga.
# It works out of the box for CJK (Chinese, Japanese, Korean) and other
# non-whitespace-segmented languages via the TokenBigram tokenizer.
FROM groonga/pgroonga:4.0.8-debian-17

# Install pgvector on top of the pgroonga base image (which already provides
# pgroonga, the Groonga library, and the PostgreSQL PGDG package repository).
# Unpinned: PGDG drops superseded builds, so an exact version stops resolving.
RUN apt-get update && apt-get install -y --no-install-recommends \
    postgresql-17-pgvector \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*
