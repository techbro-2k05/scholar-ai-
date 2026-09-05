# Scholar AI — AI-TA Paper Analysis

An AI-driven framework that analyzes research papers for bias, research quality, Grice's Maxims coverage, and Bloom's Taxonomy viva questions.

## Features

- **User registration & JWT authentication** with password pepper
- **PDF upload & automated analysis** — bias scoring, quality assessment, Grice coverage
- **Bloom's Taxonomy viva questions** with model answers
- **Grice weight customization** with proportional rebalancing
- **Modern web UI** — dark theme, drag-and-drop upload, interactive charts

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
| GET | `/api/papers/` | List user's papers |
| GET | `/api/papers/<id>/analysis/` | Get analysis results |
| POST | `/api/grice/weights/` | Set Grice maxim weights |

## Running Tests

```powershell
cd new_backend
python manage.py test basemodel.tests
```

## LLM Configuration

By default, `LLM_PROVIDER=mock` returns deterministic analysis results without external services.

To use Ollama locally:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2:latest
```

Install optional dependencies: `pip install ollama`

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

## Admin

Create a superuser to access `/admin/`:

```powershell
python manage.py createsuperuser
```
