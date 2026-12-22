# KnowledgePilot AI

RAG-powered knowledge research agent: FastAPI + Neon Postgres (pgvector) + Google Gemini,
with a React/Vite frontend. See [docs/architecture.md](docs/architecture.md).

## Backend quick start

```bash
cd backend
python -m venv .venv
.venv/Scripts/activate          # Windows; use `source .venv/bin/activate` elsewhere
pip install -e ".[dev]"
cp .env.example .env            # fill in DATABASE_URL, MIGRATION_DATABASE_URL, JWT_SECRET

python -m app.db.migrate upgrade
uvicorn app.main:create_app --factory --reload
```

## Checks

```bash
cd backend
ruff check . && ruff format --check . && mypy && pytest
```

Database integration tests run when `TEST_DATABASE_URL` points at a disposable Postgres with
pgvector whose database name contains `test` (they drop and recreate the schema). CI runs them
against a `pgvector/pgvector:pg16` service container — never against Neon.
