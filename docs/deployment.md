# Deployment and CI/CD runbook

Everything runs on free tiers: **Neon** (Postgres + pgvector), **Render** (FastAPI backend),
**Vercel** (React frontend), **GitHub Actions** (CI). No payment card is needed.

```
PR ──▶ GitHub Actions: Backend CI (lint, types, migrations on a throwaway DB, tests on a
       throwaway DB, RAG quality gate, pip-audit) + Frontend CI (npm audit, lint, types, tests,
       build). Vercel builds a preview deployment of frontend changes.
merge to main ──▶ the same CI runs on main
               ├─▶ Render: deploys the backend only after the commit's checks pass
               │   (autoDeployTrigger: checksPass) and only if backend/ changed. Migrations run
               │   at start-up, and traffic switches only when /health answers.
               └─▶ Vercel: production build of frontend/ (skipped when it didn't change)
after deploy ──▶ "Post-deploy smoke test" workflow (manual, plus daily): read-only checks
                 against the live URLs
```

PR workflows never use production credentials or databases. Tests use Postgres service containers that are created and thrown away for each run.

## 1. One-time setup

### Neon
1. Create a project in the region nearest your Render region.
2. Copy two connection strings: the **pooled** one (the host contains `-pooler`) for the app, and the **direct** one for migrations. Both must include `sslmode=require`.
3. Optional: create a `dev` branch (free) to run `python -m app.evaluation` without touching production data.

### Render (backend)
1. **New → Blueprint**, then choose this repository. Render reads `render.yaml`.
2. Enter the secrets: `DATABASE_URL` (pooled), `MIGRATION_DATABASE_URL` (direct), `GEMINI_API_KEY`, `CORS_ORIGINS` (your Vercel production URL), and optionally `CORS_ORIGIN_REGEX` (see Vercel previews below). Render generates `JWT_SECRET`.
3. Check `https://<service>.onrender.com/health/ready` returns `{"status":"ok","database":"ok"}`.
4. If the service was created before this change, open **Settings → Build & Deploy** and confirm **Auto-Deploy = After CI Checks Pass**. A Blueprint sync applies it too.

### Supabase Storage (original files, optional)
Free plan, no card: 1 GB of storage.
1. Create a project at supabase.com. Then go to **Storage → New bucket**, name it `documents`, and leave **Public bucket off** (it must be private).
2. Copy the **Project URL** (`https://<ref>.supabase.co`) and the **secret / `service_role` key** (Project Settings → API Keys). The secret key bypasses Row Level Security, so it lives only on Render, never in the frontend or the repository.
3. On Render set `STORAGE_BACKEND=supabase`, `SUPABASE_URL` and `SUPABASE_SERVICE_KEY`, then deploy. New uploads get a **Download** button. Documents uploaded earlier have no stored original.
4. Objects are named `<user id>/<random id>`, never by filename. The backend deletes them with the document and when a file is replaced. If storage is down, uploads fail with 503 rather than silently skipping the file.
5. Free Supabase projects pause after about a week without activity; restore the project from the dashboard if uploads start failing with `storage_unavailable`.

### Vercel (frontend)
1. **Add New → Project**, import this repository, and set **Root Directory = `frontend`**. The framework, build and output settings come from `frontend/vercel.json`.
2. **Environment Variables:** set `VITE_API_URL = https://<service>.onrender.com` for both **Production** and **Preview**. Optionally set `VITE_MAX_UPLOAD_MB` (default 10, should match the backend's `MAX_UPLOAD_BYTES`). Without `VITE_API_URL` the production build fails on purpose, so a deploy can't silently point at `localhost`.
3. Deploy. Then add the production URL (for example `https://knowledgepilot.vercel.app`) to `CORS_ORIGINS` on Render.
4. **Previews:** to let preview URLs call the API, set `CORS_ORIGIN_REGEX` on Render to an **anchored pattern for your own project and team only**, for example `^https://knowledgepilot-[a-z0-9-]+-yourteam\.vercel\.app$`. Patterns with `.*` or `.+`, or without anchors, are rejected at start-up.
5. If the backend gets a custom domain, add it to `connect-src` in `frontend/vercel.json` (it allows `https://*.onrender.com` by default).

### GitHub
1. **Settings → Branches → Add rule for `main`:** require a pull request, and require these status checks: `Lint & type check`, `Migration validation`, `Unit & integration tests`, `Dependency vulnerability audit`, and `Lint, type check, test & build`. Also require the branch to be up to date.
2. **Settings → Secrets and variables → Actions → Variables:** add `BACKEND_URL` and `FRONTEND_URL`. These are public URLs, not secrets, and the smoke test uses them.

## 2. Releasing
1. Open a PR and wait for CI (and the Vercel preview).
2. Merge. The backend deploys after CI passes on `main`, about 3–6 minutes. The frontend deploys right away.
3. Confirm: **Actions → Post-deploy smoke test → Run workflow**, optionally with the merge commit SHA as `expect_version`. The workflow waits until `/health` reports that commit, then checks readiness, security headers, disabled docs, enforced auth, CORS, and the frontend's CSP and SPA routing.

## 3. Rolling back
- **Backend:** Render dashboard → service → **Events** → pick a previous deploy → **Rollback**. Migrations are additive (expand first, contract in a later release), so older code still works against the newer schema.
- **Frontend:** Vercel → Deployments → previous production deployment → **Instant Rollback**.
- Then revert the bad commit with a PR, so `main` matches what's deployed.

## 4. Migrations policy
- Each migration is a new numbered SQL file, applied in one transaction under an advisory lock and recorded with a checksum. Never edit an applied migration; CI's `verify` and the checksums catch that.
- Changes must be backward compatible: add nullable columns or columns with defaults, and add tables and indexes. Drop old columns or tables only in a later release, once no deployed code uses them.
- On Render's free plan migrations run at start-up, because there's no pre-deploy command. If a migration fails, the new instance never becomes healthy and Render keeps the previous version serving.

## 5. Environment variables

| Where | Variable | Notes |
|---|---|---|
| Render | `DATABASE_URL` | Neon pooled URL (secret) |
| Render | `MIGRATION_DATABASE_URL` | Neon direct URL (secret) |
| Render | `GEMINI_API_KEY` | Google AI Studio key (secret). Without it, uploads and keyword search still work, but embeddings, chat and the agent are off |
| Render | `JWT_SECRET` | Generated by Render; rotating it signs everyone out |
| Render | `CORS_ORIGINS`, `CORS_ORIGIN_REGEX` | Frontend origins |
| Render | `STORAGE_BACKEND`, `SUPABASE_URL`, `SUPABASE_SERVICE_KEY` | Optional original-file storage (secret key) |
| Render | `OCR_*`, `MAX_OCR_DOCUMENTS_PER_USER_PER_DAY` | OCR limits; OCR is on whenever `GEMINI_API_KEY` is set |
| Render | `ENV=production`, `TRUST_PROXY=true` | Set in `render.yaml` |
| Render | Limits and quotas | See `backend/.env.example`; all optional |
| Vercel | `VITE_API_URL` | Backend origin, required for builds |
| GitHub | `BACKEND_URL`, `FRONTEND_URL` | Repository *variables* for the smoke test |

## 6. Free-tier behavior
- **Render:** the instance sleeps after 15 minutes idle, and the first request afterwards takes about 1 minute (the frontend says the server may be waking up). There are 750 instance hours a month and a single instance, which the in-memory rate limits assume.
- **Neon:** compute scales to zero when idle (the pool's minimum size is 0, and `/health` never touches the database). Storage is limited, so delete documents you no longer need.
- **OCR:** each scanned PDF or image is one Gemini request (up to `OCR_MAX_PAGES` pages) and counts against the per-user daily OCR limit. Text PDFs never use OCR.
- **Gemini:** per-minute and per-day request limits. The app paces calls, retries with backoff, caches embeddings, and enforces per-user daily quotas. Quota errors show as "AI service quota" messages.
