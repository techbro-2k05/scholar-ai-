# Scholar AI — AI-TA Paper Analysis

An AI-driven framework that analyzes research papers for bias, research quality, Grice's Maxims coverage, and Bloom's Taxonomy viva questions.

## Features

- **User registration & JWT authentication** with password pepper
- **Role-based access** for Students and Teaching Assistants (TAs)
- **PDF upload & automated analysis** — bias scoring, quality assessment, Grice coverage, claim audits, statistical justification, and detected-bias evidence
- **TA dashboard** — TAs can review all student submissions and open any student's analysis
- **Student dashboard** — students can view only their own papers and evaluations
- **Global Grice weights** — TAs can set weights outside individual papers; new analyses use the latest global values
- **Auditable weighting** — each report keeps the Grice weights applied when it was evaluated
- **Bloom's Taxonomy viva workflow** — students answer questions, resubmit until locking, and cannot edit locked answers
- **AI viva grading** — after locking, the configured LLM compares the student answer with the model answer and stores a score from 0 to 10 plus feedback
- **TA marking override** — TAs can review the AI score and replace it when the evaluation is incorrect
- **Modern web UI** — dark theme, drag-and-drop upload, interactive charts, role-aware dashboards, and viva marking controls

## Current Progress

The main product workflow is implemented and validated:

- Backend models, serializers, views, migrations, and frontend contracts are synchronized.
- Student and TA permissions are enforced by the API.
- Students cannot access other students' papers or model answers before locking an answer.
- TAs can view all submissions, global Grice settings, student answers, model answers, AI scores, and feedback.
- Mock, Gemini, and Ollama providers support viva-answer grading through the same provider interface.
- The current backend suite contains 38 passing tests.

## Design Documentation

- [Architecture review](ARCHITECTURE_REVIEW.md) — finalized architecture assessment, strengths, risks, mitigations, and production recommendations.
- [Architecture diagram](architecture.mmd) — Mermaid component and data-flow diagram.
- [Requirements catalog](REQUIREMENTS.md) — functional and non-functional requirements served by the website.
- [Design choices](DESIGN_CHOICES.md) — implementation decisions and their rationale.

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
copy .env.example .env

# 4. Run migrations
cd new_backend
python manage.py migrate

# 5. Start the server
python manage.py runserver 8000
```

Open **http://localhost:8000** in your browser.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/auth/register/` | Register new user |
| POST | `/api/auth/login/` | Login (returns JWT) |
| POST | `/api/auth/refresh/` | Refresh access token |
| POST | `/api/papers/upload/` | Upload PDF + analyze |
| GET | `/api/papers/` | List own papers for students or all student papers for TAs |
| GET | `/api/papers/<id>/analysis/` | Get analysis results and report details |
| GET | `/api/papers/<id>/viva-questions/` | Get viva questions and role-appropriate answers/evaluations |
| POST | `/api/papers/<id>/viva-questions/` | Save a student viva answer |
| PUT | `/api/papers/<id>/viva-questions/` | Lock a student answer or save a TA score override |
| GET | `/api/papers/<id>/bias-detections/` | Get detected bias records |
| GET | `/api/papers/<id>/analysis-history/` | Get analysis history snapshots |
| GET | `/api/grice/weights/` | Get current global Grice weights |
| POST | `/api/grice/weights/` | TA-only update of global Grice weights |

## Running Tests

```powershell
cd new_backend
python manage.py test basemodel.tests
```

## LLM Configuration

By default, `LLM_PROVIDER=mock` returns deterministic analysis and viva-grading results without external services. When a student locks an answer, the provider compares the student answer with the model answer and persists `ai_score` and `feedback`.

To use Ollama locally:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2:latest
```

Install optional dependencies: `pip install ollama`

To use Gemini, configure the provider and API key in `.env`:

```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=your-key
GEMINI_MODEL=gemini-2.5-flash
```

## Project Structure

```
AI-TA/
├── new_backend/          # Django REST API
│   ├── basemodel/        # Main app (models, views, tasks)
│   └── manage.py
├── frontend/             # Web UI (templates + static)
│   ├── templates/
│   └── static/
├── requirements.txt
├── DESIGN_CHOICES.md
└── .env.example
```

## Answer Lifecycle

1. A student sees the viva question but not the model answer.
2. The student saves or resubmits an answer while it is editable.
3. The student submits and locks the answer.
4. The configured AI provider compares the answer with the model answer and stores a score from 0 to 10 with feedback.
5. A TA reviews the answer, model answer, AI score, and feedback.
6. The TA may override the score. The effective score is the TA override when present; otherwise it is the AI score.

## Admin

Create a superuser to access `/admin/`:

```powershell
python manage.py createsuperuser
```
