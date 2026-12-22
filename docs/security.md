# Security model

KnowledgePilot AI stores private documents per user and sends excerpts of them to an LLM.
This page lists the main threats, the control for each, and the test that proves it.

| Threat | Control | Tested in |
|---|---|---|
| Unauthenticated access | Every non-public route requires a bearer JWT. The route list is pinned so a new route has to be reviewed. | `test_security_unit.py::test_every_protected_route_requires_a_token` |
| Forged or stale tokens | HS256 is pinned (no `none` and no algorithm confusion). `sub`, `exp`, `iat` and `iss` are required, and `type=access`. The user is re-checked on every request. | `test_forged_or_invalid_tokens_are_rejected`, `test_tampered_payload_breaks_signature` |
| One user reading or changing another user's data (IDOR) | Every query filters on `user_id`. Composite foreign keys tie chunks and messages to their owner. Another user's IDs return 404, never 403. Agent tool arguments are ownership-checked. | `test_security_db.py::test_other_users_cannot_touch_any_resource`, `test_agent_db.py` |
| Password guessing | argon2id hashing. Per-IP auth rate limit. **Per-account lockout** after `LOGIN_MAX_FAILURES` failures in `LOGIN_FAILURE_WINDOW_S`, applied to any email so it doesn't reveal which accounts exist. Uniform login timing. | `test_login_is_throttled_*`, `test_account_lockout_after_failed_logins` |
| SQL injection | Only parameterized SQL. Full-text queries are built from `to_tsvector` lexemes with `quote_literal`, never from raw text. | `test_sql_injection_payloads_are_inert` |
| Prompt injection from documents or questions | Sources are wrapped in `<source>` blocks. Text that looks like a delimiter (including spaced forms such as `< /source >`) is defanged. Attributes are escaped. The system prompt tells the model that source text is data. The agent can only call read-only tools with validated arguments. | `test_prompt_delimiters_cannot_be_forged`, `test_chat_prompt_injection_is_neutralised` |
| Hallucinated answers | Evidence gate. "Not found" answers without a model call. Citation validation. Grounding score and warnings. | `test_rag_*`, evaluation gate |
| Malicious uploads | Extension allowlist plus magic-byte check. Size limit enforced before parsing (413). Zip-bomb ratio and size guards for DOCX. Page, character and chunk limits. Cooperative timeout. Sanitized filenames. `defusedxml`. | `test_ingestion_parsers.py`, `test_filenames_are_sanitised`, `test_oversized_body_is_rejected_before_parsing` |
| Resource exhaustion and cost | Per-user rate limits (API, upload, chat, agent). Concurrency limits for ingestion and agent runs. Per-user daily Gemini quotas. Hard agent step, call and time budgets. DB statement timeouts and pooling. | `test_agent_db.py::test_runaway_planner_hits_hard_limits`, quota tests |
| XSS in the frontend | Model and document text is rendered as React text through a Markdown-subset parser. `dangerouslySetInnerHTML` is banned by lint. | `frontend/src/test/units.test.tsx` |
| Clickjacking and sniffing | `X-Frame-Options: DENY`, `nosniff`, `no-referrer` and `no-store` on API responses. In production, also `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'` and HSTS. `vercel.json` sets headers for the frontend. | `test_security_headers`, `test_production_hardening` |
| Header injection and log forging | Incoming `X-Request-ID` must match `^[A-Za-z0-9_-]{8,64}$`, otherwise it's replaced. | `test_untrusted_request_ids_are_replaced` |
| Information leaks | One error envelope with no stack traces or SQL. API docs are disabled in production. Secrets are `SecretStr` and never logged. | `test_errors_do_not_leak_internals` |
| Vulnerable dependencies | CI runs `pip-audit` on the runtime tree and `npm audit --omit=dev --audit-level=high`. | `.github/workflows/*.yml` |
| Secrets in the repository | Secrets come only from environment variables. `render.yaml` uses `sync: false` and `generateValue`. PR workflows use throwaway databases and never use production credentials. | review |

## Known residual risks

- **No token revocation.** Access tokens are stateless and valid until they expire (`JWT_EXPIRE_MINUTES`, default 60). Signing out clears the token in the browser only.
- **Registration shows that an email is taken** (409). This is a usability trade-off. The per-IP auth rate limit slows enumeration.
- **Rate limits and lockouts are per process.** That's fine for a single free Render instance. Several instances would need a shared store.
- **Prompt injection can't be fully prevented.** The controls limit what injected text can do: the model can only answer from the sources, answers are checked for citations, and agent tools are read-only and scoped to the user.
