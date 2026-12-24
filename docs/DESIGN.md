# Remi: design

Python package in `src/remi_music/` (Typer CLI, FastAPI server) and a Vite + React + TypeScript UI in `frontend/`, built into `web/static/`.

## A request becomes a mix

1. **Read**: `intent.py`, `names.py`, `facets.py` turn words into conditions.
2. **Match**: `match.py` scores the bundled song facts (`resources/*.tsv`, see [atlas](atlas.md)); `mix.py` picks and orders.
3. **Fill gaps**: live Deezer lookups ranked by `recommender.py`, with an optional trained model (`als.py`, `item2vec.py`).
4. **Optional**: `editor.py` lets a language model choose from a shortlist and its own titles; every title is checked.

`web/engine.py` is the only place the web app touches the recommenders. `web/app.py` holds routes; slow work runs as jobs polled at `/api/jobs/{id}`.

## Data and limits

- Local files and SQLite under `REMI_HOME`; shared mode keeps one directory per Spotify account.
- Spotify access goes through one client with a shared request budget and cooldown (`spotify/usage.py`).
- Spotify sync data is not used for training or evaluation.
- `remi serve` is one process with Spotify sessions in memory.
- Hosted mode (`server.py`, `web/hosted.py`) keeps sessions, libraries, jobs and Spotify limits in Postgres, so several servers can share them. `storage.py` gives SQLite and Postgres one interface.
