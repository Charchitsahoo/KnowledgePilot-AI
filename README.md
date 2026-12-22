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

## Deploy the backend to Render (free plan)

1. Create a free Neon project, then copy its **pooled** and **direct** connection strings.
2. In Render: **New → Blueprint**, pick this repository. Render reads `render.yaml`.
3. Enter the secrets it asks for: `DATABASE_URL` (pooled), `MIGRATION_DATABASE_URL` (direct),
   `GEMINI_API_KEY` (optional), `CORS_ORIGINS`. `JWT_SECRET` is generated automatically.
4. Deploy. Migrations run automatically at start-up; check `https://<service>.onrender.com/health`.

The free instance sleeps after 15 minutes idle; the first request afterwards takes about a minute.

## Frontend (React + Vite + TypeScript + Tailwind)

```bash
cd frontend
cp .env.example .env.local   # set VITE_API_URL to your backend
npm install
npm run dev                  # http://localhost:5173
```

Checks: `npm run lint`, `npm run typecheck`, `npm test`, `npm run build`.
The backend's `CORS_ORIGINS` must include the frontend origin (e.g. `http://localhost:5173`).

## Quality and security

- Security model and tests: [docs/security.md](docs/security.md)
- RAG evaluation (golden dataset, metrics, CI gate): [docs/evaluation.md](docs/evaluation.md)

## Deployment

Free-tier stack: Neon + Render + Vercel + GitHub Actions. See [docs/deployment.md](docs/deployment.md)
for setup, the release flow (deploys gated on CI), smoke tests and rollback.
