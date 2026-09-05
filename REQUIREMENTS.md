# Scholar AI Requirements

## Product Scope

Scholar AI supports academic paper analysis and viva assessment for two primary profiles: Student and Teaching Assistant (TA). Admin is retained as a platform role for Django administration and future operational controls.

## Functional Requirements

| ID | Requirement | Served behavior |
|---|---|---|
| FR-01 | Account registration | A user can register with username, email, password, student name, branch, year, and role. |
| FR-02 | Secure login | A registered user can sign in and receive JWT access and refresh tokens. |
| FR-03 | Role identification | The application identifies Student and TA profiles and adapts the dashboard and permitted actions. |
| FR-04 | PDF upload | An authenticated student can upload a PDF project report. |
| FR-05 | Paper ownership | Students can list and open only their own papers. |
| FR-06 | TA paper access | TAs can list and open all student papers. |
| FR-07 | PDF extraction | The system extracts text and detects common academic sections from an uploaded PDF. |
| FR-08 | Bias analysis | The system produces an overall bias score, summary, detected bias records, evidence, explanations, and recommendations. |
| FR-09 | Claim auditing | The system compares report claims with available empirical indicators and classifies alignment as understated, supported, overclaimed, or false/unanchored. |
| FR-10 | Quality analysis | The system evaluates Quantity, Quality, Relevance, and Manner using an LLM-backed rubric. |
| FR-11 | Statistical report | The system calculates weighted quality, z-score, percentile, standard error, and 95% confidence interval in backend code. |
| FR-12 | Global Grice configuration | A TA can set Quantity, Quality, Relevance, and Manner weights globally; values must sum to 100. |
| FR-13 | Weight auditability | Each analysis report records the global weights applied when it was evaluated. |
| FR-14 | Viva generation | The system generates Bloom's Taxonomy Level 2/3 viva questions and model answers. |
| FR-15 | Student answer submission | A student can save and resubmit an answer while it remains editable. |
| FR-16 | Student answer locking | A student can submit and lock an answer; locking requires a non-empty answer. |
| FR-17 | Model-answer protection | Students cannot see the model answer before locking their answer. |
| FR-18 | AI viva grading | On lock, the configured LLM compares the student answer with the model answer and stores a 0-10 score and feedback. |
| FR-19 | TA grading review | A TA can see the student answer, model answer, AI score, feedback, and effective score. |
| FR-20 | TA score override | A TA can replace the AI score with a score from 0 to 10. |
| FR-21 | Effective score | The displayed effective score prefers TA override, then AI score, then legacy user score. |
| FR-22 | Locked-answer integrity | Students cannot edit or resubmit answers after locking, marking, or override. |
| FR-23 | Analysis history | Authenticated users can retrieve stored analysis history for an accessible paper. |
| FR-24 | API throttling | Login, uploads, analysis access, and global weight updates are rate limited. |
| FR-25 | Report visualization | The UI renders bias, quality, Grice coverage, detailed report sections, claim audits, bias detections, and viva state. |

## Non-Functional Requirements

| ID | Requirement | Target or constraint |
|---|---|---|
| NFR-01 | Security | Authentication, role authorization, ownership checks, password peppering, and throttling must be enforced server-side. |
| NFR-02 | Confidentiality | A student must never receive another student's paper or a pre-lock model answer through protected APIs. |
| NFR-03 | Integrity | Locked answers and historical applied weights must remain immutable from the student's perspective. |
| NFR-04 | Auditability | Store analysis reports, AI scores, feedback, TA overrides, statuses, and timestamps needed to explain results. |
| NFR-05 | Reliability | Provider failures must not silently produce a false grade; the workflow records fallback feedback requiring TA review. |
| NFR-06 | Determinism | Backend weighting and statistical calculations must be reproducible for the same validated inputs. |
| NFR-07 | Extensibility | LLM providers must be replaceable without changing API or frontend grading behavior. |
| NFR-08 | Maintainability | Domain responsibilities remain separated across views, serializers, models, prompts, providers, tasks, and frontend modules. |
| NFR-09 | Testability | Core workflows must be testable without external LLM services through the mock provider. |
| NFR-10 | Usability | The interface must provide clear role-aware dashboards, upload feedback, expandable reports, answer controls, and grading feedback. |
| NFR-11 | Accessibility | Forms and controls should use labels, keyboard-accessible buttons, readable contrast, and meaningful status text. |
| NFR-12 | Performance | Local mock analysis should remain suitable for interactive development; production analysis should move off the request thread. |
| NFR-13 | Scalability | Production deployment should support PostgreSQL and background workers for concurrent users and long-running LLM calls. |
| NFR-14 | Deployability | The application should run as one Django deployment with environment-based secrets and provider configuration. |
| NFR-15 | Observability | Production should record request failures, provider calls, analysis duration, grading failures, and authorization denials without exposing secrets. |
| NFR-16 | Data protection | Uploaded PDFs and generated analysis artifacts should use controlled storage, size limits, validation, backups, and retention rules. |
| NFR-17 | Compatibility | The web UI should work in current desktop and mobile browsers supported by the deployment environment. |
| NFR-18 | Recovery | Database migrations and backups must allow restoration of users, reports, grading states, and audit history. |

## Acceptance Summary

The current implementation satisfies the core functional requirements through the Django API and frontend workflow. The main non-functional production hardening items are documented in [ARCHITECTURE_REVIEW.md](ARCHITECTURE_REVIEW.md), especially PostgreSQL, background processing, secure token storage, upload scanning, observability, and versioned AI grading metadata.
