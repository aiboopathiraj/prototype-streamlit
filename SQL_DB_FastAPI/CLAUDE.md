# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A small FastAPI service backed by a SQLAlchemy database (SQLite file `test.db`). It exposes a few REST endpoints for creating and listing users, and defines a payment table that is not yet wired to any route. There is no README, no test suite, and no linting configured.

## Commands

- Install dependencies: `pip install -r requirements.txt` (note: `datetime` and `asyncio` in that file are stdlib, not PyPI packages, and can be removed).
- Run the API (dev server with reload): `python main.py` — this calls `uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)`. Equivalent: `uvicorn main:app --reload`.
- Interactive API docs are served at `http://127.0.0.1:8000/docs` (FastAPI Swagger UI).
- No test runner, linter, or formatter is configured.

## Architecture — the model split (most important to understand)

The codebase deliberately separates two kinds of models, and the connection between them is the non-obvious part:

- **`schema.py` — SQLAlchemy ORM models** (`UserDB`, `PaymentDetails`). These are the actual database tables (`User`, `Payment`) and live in the DB via `base = declarative_base()` from `config.py`.
- **`modal.py` — Pydantic request models** (`UserModel`, `PaymentModel`). These validate incoming request bodies. Note the filename is misspelled `modal`, not `model`.

The flow in `main.py` is: Pydantic model in → `user.model_dump()` → construct ORM `UserDB(**...)` → `session.add / commit / refresh`. The `PaymentModel` Pydantic class exists but has no corresponding endpoint yet; `PaymentDetails` is a table with no CRUD route.

## DB layer (`config.py`)

- Engine points at SQLite: `sqlite:///./test.db` (a file in the project root). Tables are auto-created at import time via `base.metadata.create_all(engine)` in `main.py`.
- `get_db_session()` is a generator dependency (`yield db`) that opens and closes a session. It is consumed in routes via `Session = Depends(get_db_session)`. Both `from sqlalchemy.orm import Session` (the type hint) and `get_db_session` (the factory) come from outside `config.py`, so the dependency wiring lives across `config.py` + `main.py`, not in one place.

## Routes (`main.py`)

- `GET /` — health check.
- `GET /all_users` — returns all `UserDB` rows; raises 404 if empty.
- `POST /create_new_user` — creates a user from `UserModel`.
- CORS is fully open (`allow_origins=["*"]`, credentials true). Note this combination is insecure for production; tighten before deploying.

Both data routes wrap logic in a bare `try/except Exception` that returns `{"error": str(e)}` with HTTP 200 — errors are not surfaced as proper status codes. Keep this in mind when adding endpoints; prefer raising `HTTPException`.

## Gotchas

- `schema.py` imports `from sqlalchemy.dialects.postgresql import ARRAY`, which is Postgres-specific and unused. The app runs on SQLite, so do not rely on it.
- In `POST /create_new_user` the route parameter and the local ORM variable are both named `user` (the parameter is shadowed after `model_dump()` is called). Functional, but confusing when editing.
- `main.py` currently commits the SQLite schema at module import, so `test.db` is mutated on every app start.
