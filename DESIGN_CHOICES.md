# Design Choices — Scholar AI (AI-TA)

This document records key architectural and implementation decisions for the AI-TA Django application.

## 1. Frontend: Single-Page App via Django Templates

**Decision:** Serve a vanilla JavaScript SPA from Django templates instead of Streamlit.

**Rationale:**
- Single deployment unit — no separate Streamlit process on port 8501
- Better UX control with custom dark-theme UI, drag-and-drop upload, and Chart.js visualizations
- JWT tokens stored in `localStorage`; all API calls go to the same origin (`/api/`)
- Matches REQ-006 visualization requirements (bias donut, Grice bars, expandable viva Q&A)

## 2. Synchronous Analysis in Upload Request

**Decision:** Run `analyze_document()` synchronously inside `DocumentUploadView.post()`.

**Rationale:**
- Aligns with PRD REQ-004: analysis completes before the upload response returns
- Simplifies the frontend — no polling required for the primary flow
- Mock LLM keeps response times under 2 seconds for development/testing
- Failed analyses delete the DB record and return HTTP 500 (REQ-004 acceptance criteria)

## 3. LLM Providers and Deterministic Scoring

**Decision:** The LLM scores four Grice maxims (0–100) and audits claims. Python computes the TA-weighted quality score, z-score, percentile, SE, and 95% CI.

**Pipeline:**
1. Heuristic claim/metric extraction, then a scientific-auditor prompt (UNDERSTATED / SUPPORTED / OVERCLAIMED / FALSE_OR_UNANCHORED).
2. Examiner prompt returns maxim critiques and Bloom L2/L3 viva questions — no math.
3. Pydantic validates the payload; `FinalVerifiedReport.from_llm_evaluation` applies TA weights against cohort N(70, 12), n=30.

**Rationale:** Asking the model for z-scores produces inconsistent grading. Bias stays claim-vs-data; quality is a weighted rubric like a TA mark sheet.

## 4. Password Pepper via Custom Auth Backend

**Decision:** `PepperModelBackend` appends `PASSWORD_PEPPER` before `check_password()`; registration uses `make_password(password + pepper)`.

**Rationale:**
- REQ-001/REQ-002 require peppered password hashing
- Backend is pluggable — Django's default backend remains as fallback
- Pepper value comes from environment, never hardcoded in production

## 5. API URL Structure (PRD-Aligned)

**Decision:** Use PRD endpoint paths:

| Method | Endpoint |
|--------|----------|
| POST | `/api/auth/register/` |
| POST | `/api/auth/login/` |
| POST | `/api/auth/refresh/` |
| POST | `/api/papers/upload/` |
| GET | `/api/papers/<id>/analysis/` |
| POST | `/api/grice/weights/` |

Extended endpoints (`/api/papers/`, viva-questions, bias-detections, analysis-history) are included for completeness.

## 6. Data Model

**Decision:** Core models per the specification document:

- `UserProfile` — OneToOne with Django User
- `DocumentAnalysis` — main paper record with JSON fields for Grice/viva data
- `VivaQuestion`, `BiasDetection`, `AnalysisHistory` — normalized related records populated during analysis
- `GriceWeights` — per-user weight preferences with sum-to-100 validation

**Rationale:** JSON fields on `DocumentAnalysis` provide fast serialization; related models enable future querying and viva answer submission.

## 7. PDF Processing Pipeline

**Decision:** PyPDF2 for text extraction; section detection via regex; chunk metadata stored as JSON (Chroma optional).

**Rationale:**
- PyPDF2 is lightweight and sufficient for text-based academic PDFs
- Full Chroma/sentence-transformers stack is optional (commented in requirements.txt) to keep install size manageable
- Chunk metadata path (`media/analysis/<id>/chroma_db/chunks.json`) preserves the ingestion contract for future vector retrieval

## 8. Parallel Bias + Bloom Generation

**Decision:** `ThreadPoolExecutor(max_workers=2)` runs bias analysis and Bloom question generation concurrently.

**Rationale:** REQ-004 requires parallel execution; threading is sufficient for I/O-bound LLM calls without Celery/Redis complexity.

## 9. Rate Limiting

**Decision:** DRF throttles on login (5/min), upload (5/min), analysis (30/min), Grice weights (10/min).

**Rationale:** REQ-002 requires login rate limiting; upload throttling protects against resource exhaustion per the TRD.

## 10. Test Strategy

**Decision:** Django `TestCase` + DRF `APIClient` with mocked `analyze_document` for upload tests and mocked `extract_pdf_text` for task tests.

**Rationale:**
- Tests cover models, serializers, API endpoints, ownership checks, Grice validation, and the full analysis pipeline
- No external services required in CI
- `@override_settings(MEDIA_ROOT=...)` isolates file storage

## 11. Security Notes for Production

- Set `DEBUG=False` and strong `SECRET_KEY` / `PASSWORD_PEPPER`
- Use PostgreSQL instead of SQLite
- Configure HTTPS and restrict `CORS_ALLOWED_ORIGINS`
- Switch `LLM_PROVIDER` to `ollama` or `gemini` with proper API keys
- Add file size validation and virus scanning for uploads
