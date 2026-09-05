# Scholar AI Architecture Review

**Status:** Finalized for the current implementation  
**Review date:** 2026-09-05  
**Scope:** Django backend, vanilla JavaScript frontend, paper analysis, role-based access, Grice configuration, and viva grading

## 1. Executive Summary

Scholar AI is a single-deployment Django application with a same-origin vanilla JavaScript interface. Django serves the UI, exposes REST endpoints, enforces authentication and role permissions, persists analysis data, and coordinates PDF/LLM processing. The design is appropriate for a departmental or prototype academic evaluation tool because it keeps deployment simple while maintaining explicit backend ownership and grading rules.

The architecture is functionally complete for the current product scope: students submit and lock answers; the configured AI provider compares answers against model answers; TAs review and override marks; TAs configure global Grice weights; and reports retain the weighting configuration applied during analysis.

See [architecture.mmd](architecture.mmd) for the component view.

## 2. Architectural Decisions

### Presentation

- Django templates provide the application shell.
- Vanilla JavaScript owns screen transitions, API calls, charts, report rendering, and viva controls.
- Chart.js renders the bias visualization.
- JWT access and refresh tokens are used for API authentication.

### Backend

- Django REST Framework exposes authentication, papers, analysis, viva, bias, history, and Grice endpoints.
- `UserProfile.role` controls Student, TA, and Admin behavior.
- Ownership checks are enforced server-side; frontend hiding is only a usability feature.
- DRF throttles protect login, uploads, analysis access, and global-weight updates.

### Analysis

- PDF text is extracted with PyPDF2.
- Section detection and chunk metadata are persisted under media analysis storage.
- The provider abstraction supports mock, Gemini, and Ollama implementations.
- Pydantic validates LLM output before deterministic quality and statistical calculations are applied.
- Python computes weighted Grice quality, percentile, standard error, and confidence interval values rather than asking the LLM to calculate them.

### Viva grading

- The model answer is generated with each viva question.
- A student can save and resubmit while the answer is editable.
- Locking triggers provider-level AI grading with a 0-10 score, feedback, strengths, and missing points.
- The score is persisted as `ai_score` and the feedback as `feedback`.
- A TA can override the score; `effective_score` prefers the override, then the AI score, then the legacy user score.
- Locked, marked, and overridden answers cannot be edited by students.

### Global Grice weights

- TAs update one global configuration through `/api/grice/weights/`.
- Weights must sum to 100.
- New analyses use the latest global values.
- Analysis reports store the applied weighting snapshot, preserving historical auditability.

## 3. Strengths

- **Clear authority boundary:** permissions and grading decisions live in the API, not only in JavaScript.
- **Provider portability:** the same grading contract works with mock, Gemini, and Ollama.
- **Deterministic scoring:** weighted quality and statistical calculations are reproducible.
- **Auditability:** report snapshots and normalized viva records preserve how a result was produced.
- **Low operational complexity:** one Django deployment and SQLite for local development.
- **Testability:** the mock provider permits deterministic tests without external services.

## 4. Risks and Mitigations

| Risk | Current mitigation | Production recommendation |
|---|---|---|
| Synchronous analysis increases request duration | Mock provider and throttling | Move analysis to a background queue such as Celery/RQ with status polling |
| SQLite is unsuitable for concurrent production writes | SQLite is acceptable for local development | Use PostgreSQL with backups and migrations |
| JWT tokens in localStorage are exposed if XSS occurs | Escaped dynamic text and same-origin API | Prefer secure, HttpOnly cookie-based auth for production |
| LLM output can be incorrect or unavailable | Pydantic validation, provider fallback, TA override | Log provider/model/version and require TA review for low-confidence cases |
| AI grading may vary across model versions | Stored score and feedback, deterministic mock tests | Store prompt/version, provider, model, and grading timestamp |
| Uploads can contain malicious or oversized files | PDF extension check and throttling | Enforce byte-size limits, MIME validation, virus scanning, and isolated storage |
| Browser UI is not a substitute for authorization | Server-side ownership and role checks | Add automated permission tests for every protected endpoint |

## 5. Final Assessment

**Architecture decision: Accepted for current scope.** The system has a coherent separation between presentation, API authorization, analysis orchestration, provider integration, persistence, and audit data. The TA/student workflow is represented in both the data model and API state transitions, including AI grading and human override.

Before production deployment, the highest-priority hardening items are PostgreSQL, asynchronous analysis, secure token storage, upload scanning/limits, structured observability, and versioned AI grading metadata. These are deployment-readiness improvements rather than blockers for the current local product workflow.

## 6. Verification Evidence

The current validation checks include:

- JavaScript syntax validation with `node --check frontend/static/js/app.js`.
- Django system checks during tests.
- 38 passing tests in `basemodel.tests`, covering models, serializers, API permissions, paper access, Grice validation, answer locking, AI grading, and TA overrides.
