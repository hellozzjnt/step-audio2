# Repository Guidelines

## Project Structure & Module Organization
- `step_realtime_chat.py` – CLI agent that streams microphone audio to the Step realtime WebSocket and plays assistant replies locally.
- `web/` – web client stack:
  - `web/server.py` exposes a FastAPI bridge that proxies browser traffic to the Step realtime API.
  - `web/templates/index.html` defines the single-page UI shell.
  - `web/static/` bundles UI assets such as `style.css` and `app.js`.
- `.env` – holds secrets (e.g., `STEP_API_KEY`). Never commit edits to version control.

## Build, Test, and Development Commands
- `pip install -r requirements.txt` (or `pip install fastapi websockets sounddevice numpy python-dotenv uvicorn`) – install runtime deps.
- `python step_realtime_chat.py` – launch the terminal realtime client.
- `uvicorn web.server:app --reload` – start the FastAPI server and open `http://localhost:8000` for the browser UI.
- `python -m compileall step_realtime_chat.py web/server.py` – quick syntax sanity check before pushes.

## Coding Style & Naming Conventions
- Python files follow PEP 8 with 4-space indentation; prefer descriptive snake_case for variables and functions.
- Keep async flows explicit (`asyncio.create_task`, `await`) and document non-obvious control flow with short inline comments.
- Front-end assets use modern ES modules wrapped in IIFEs; class names follow BEM-style prefixes for clarity.

## Testing Guidelines
- Manual verification dominates: run the CLI client plus the web UI against the Step sandbox before merging.
- Add focused unit tests under `tests/` if new pure functions are introduced; name files `test_<module>.py` and use `pytest`.

## Commit & Pull Request Guidelines
- Commit messages: imperative mood, ~60 characters (`Add FastAPI proxy bridge`). Group work logically; avoid unrelated changes.
- Pull requests should summarize intent, link the relevant issue/ticket, list manual verification steps (CLI + web), and include UI screenshots when styling changes occur.

## Security & Configuration Tips
- Load sensitive keys from `.env`; never hard-code credentials in source files or commit the `.env` itself.
- When deploying externally, front FastAPI with HTTPS and authentication to guard Step API traffic.
