"""FastAPI backend for the local web UI (`themusic serve`)."""

from __future__ import annotations

import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import load_settings
from ..history import build_from_spotify
from ..intent import spotify_seeds
from ..models import Candidate, Intent, Track, norm
from . import engine
from .jobs import Job, JobManager
from .library import Library, account_path
from .playlists import PlaylistStore
from .services import PreviewCache, ProgressCatalog, Services

STATIC_DIR = Path(__file__).parent / "static"


class PromptIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    length: int | None = Field(default=None, ge=5, le=100)
    discovery: float | None = Field(default=None, ge=0.0, le=1.0)


class RecommendIn(BaseModel):
    n: int = Field(default=30, ge=5, le=100)


class SaveTrack(BaseModel):
    name: str
    artist: str
    spotify_uri: str | None = None


class LocalTrack(SaveTrack, extra="allow"):
    """Keep the full candidate, including scores and explanations."""

    key: str


class PlaylistIn(BaseModel):
    id: str | None = None
    title: str = Field(max_length=500)
    description: str = Field(max_length=1000)
    tracks: list[LocalTrack] = Field(max_length=100)
    saved: bool


class SaveIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=300)
    public: bool = False
    tracks: list[SaveTrack] = Field(min_length=1, max_length=100)


def intent_json(i: Intent) -> dict:
    return asdict(i)


def track_json(t: Track) -> dict:
    return {"key": t.key, "name": t.name, "artist": t.artist, "image_url": t.image_url,
            "deezer_id": t.deezer_id, "spotify_uri": t.spotify_uri, "has_preview": bool(t.deezer_id)}


def create_app(services: Services, jobs: JobManager | None = None,
               static_dir: Path | None = STATIC_DIR, warm: bool = False) -> FastAPI:
    """Build the app. `warm=True` precomputes the taste view in the background so the
    first visit to "Your taste" doesn't wait on ~50 cold Deezer lookups."""
    app = FastAPI(title="The Music", docs_url="/api/docs", openapi_url="/api/openapi.json")
    jobs = jobs or JobManager()
    previews = PreviewCache()
    playlists = PlaylistStore(services.library_home or load_settings().home)
    login_state: dict[str, Any] = {"status": "idle", "error": None, "url": None}
    app.state.services, app.state.jobs = services, jobs

    # ---- helpers ---------------------------------------------------------
    library_cache: dict[str, Library] = {}

    def library() -> Library | None:
        if not services.library_home or not services.logged_in():
            return None
        try:
            account = (services.me() or {}).get("id")
            if not account:
                return None
            path = account_path(services.library_home, account)
            if not path.is_dir():
                return None
            if account not in library_cache:
                library_cache[account] = Library.read(path)
            return library_cache[account]
        except (RuntimeError, OSError, ValueError, KeyError, TypeError, httpx.HTTPError):
            return None

    @app.get("/api/library")
    def browse_library():
        from fastapi.responses import JSONResponse

        lib = library()
        return JSONResponse({"date": lib.date, "rows": lib.rows} if lib else None,
                            headers={"Cache-Control": "private, no-store"})

    def playlist_owner() -> str:
        if not services.logged_in():
            return "guest"
        try:
            account = (services.me() or {}).get("id")
        except Exception:
            account = None
        if not account:
            raise HTTPException(503, "Cannot identify the current Spotify account.")
        return f"spotify:{account}"

    @app.get("/api/playlists")
    def list_playlists(response: Response, playlist_id: str | None = None) -> list[dict]:
        response.headers["Cache-Control"] = "private, no-store"
        return playlists.list_for(playlist_owner(), playlist_id)

    @app.post("/api/playlists")
    def write_playlist(body: PlaylistIn) -> dict:
        tracks = [track.model_dump(exclude_unset=True) for track in body.tracks]
        result = playlists.write(playlist_owner(), body.title, body.description, tracks,
                                 body.saved, body.id)
        if result is None:
            raise HTTPException(404, "Unknown playlist")
        return result

    def enrich(t: Track) -> Track:
        """Fill in cover art / preview for tracks that came from Spotify history."""
        if t.image_url and t.deezer_id:
            return t
        finder = getattr(services.catalog, "find_track", None)
        try:
            hit = finder(t.name, t.artist) if finder else None
        except Exception:  # display extras are best-effort
            hit = None
        if hit:
            t.image_url = t.image_url or hit.image_url
            t.deezer_id = t.deezer_id or hit.deezer_id
        if not t.image_url and services.logged_in():
            try:
                t.image_url = services.spotify().cover_art(t.name, t.artist)
            except Exception:  # An unavailable cover should never fail a playlist.
                pass
        return t

    def candidates_json(cands: list[Candidate], discovery: float, prompt_mode: bool, taste,
                        job: Job) -> list[dict]:
        lib = library()
        out = []
        for i, c in enumerate(cands):
            job.update(0.9 + 0.09 * i / max(len(cands), 1), "Fetching cover art")
            enrich(c.track)
            out.append({
                **track_json(c.track),
                "score": round(c.score, 3),
                "features": {k: round(v, 3) for k, v in c.features.items()},
                "contributions": engine.contributions(c, discovery, prompt_mode),
                "sources": sorted(c.sources),
                "tags": c.track.tags[:6],
                "known": taste.knows(c.track) or bool(lib and lib.contains(c.track)),
            })
        return out

    def expected_calls(intent: Intent, taste) -> dict[str, int]:
        cfg = engine.build_recommender(services.catalog, services.embedder, taste).cfg
        tags = len(intent.moods) + len(intent.genres)
        return {
            "similar": len(intent.seed_artists) + min(cfg.taste_artists, len(taste.artist_weights)),
            "top": cfg.max_artists,
            "mood": tags * (1 + min(len(intent.seed_artists), 3)),
            "tags": 80,
        }

    # ---- status & taste ----------------------------------------------------
    @app.get("/api/status")
    def status() -> dict:
        taste = services.taste()
        user, user_error = None, None
        try:
            me = services.me()
            if me:
                images = me.get("images") or []
                user = {"id": me.get("id"), "name": me.get("display_name") or me.get("id"),
                        "image": images[0]["url"] if images else None}
        except Exception as e:
            user_error = str(e)
        return {
            "engine": engine.engine_name(),
            "catalog": type(services.catalog).__name__.lower(),
            "llm_parser": services.llm,
            "spotify_configured": services.auth is not None,
            "logged_in": services.logged_in(),
            "user": user,
            "user_error": user_error,
            "login": dict(login_state),
            "profile": {"tracks": len(taste.tracks), "artists": len(taste.artist_weights),
                        "synced_at": services.history_mtime()},
        }

    # The taste view is a pure function of the profile, but cold it costs ~50 Deezer
    # lookups (~7s). It stays a plain GET rather than a job so it never queues behind a
    # playlist on the single job worker; instead it's memoized per profile version and
    # warmed at startup.
    taste_memo: dict[tuple, dict] = {}
    taste_lock = threading.Lock()

    def taste_fingerprint(taste) -> tuple:
        return (services.history_mtime(), len(taste.tracks), len(taste.artist_weights))

    @app.get("/api/taste")
    def taste_view(artists: int = 24, tracks: int = 20, genres: int = 12) -> dict:
        taste = services.taste()
        key = (artists, tracks, genres, *taste_fingerprint(taste))
        with taste_lock:  # one computation at a time; concurrent callers reuse it
            if key not in taste_memo:
                taste_memo.clear()
                taste_memo[key] = compute_taste_view(taste, artists, tracks, genres)
            return taste_memo[key]

    def compute_taste_view(taste, artists: int, tracks: int, genres: int) -> dict:
        norm_w = taste.normalized_artists()
        info = getattr(services.catalog, "artist_info", None)
        top_artists = []
        for name in taste.top_artists(artists):
            image = None
            if info:
                try:
                    a = info(name)
                    image = a.get("picture_big") or a.get("picture_medium") if a else None
                except Exception:
                    image = None
            top_artists.append({"name": name, "weight": round(norm_w.get(norm(name), 0.0), 3),
                                "image_url": image})
        top_keys = sorted(taste.track_weights, key=lambda k: -taste.track_weights[k])
        top_tracks = []
        for k in top_keys:
            t = taste.tracks.get(k)
            if t is None:
                continue
            top_tracks.append({**track_json(enrich(t)), "weight": round(taste.track_weights[k], 3)})
            if len(top_tracks) >= tracks:
                break
        # Genre mix: album genres of your top artists, weighted by how much you play them.
        mix: dict[str, float] = {}
        for name in taste.top_artists(genres):
            try:
                tags = services.catalog.artist_tags(name)
            except Exception:
                tags = []
            for rank, g in enumerate(tags[:3]):
                mix[g] = mix.get(g, 0.0) + norm_w.get(norm(name), 0.0) / (rank + 1)
        total = sum(mix.values()) or 1.0
        genre_mix = [{"genre": g, "share": round(v / total, 3)}
                     for g, v in sorted(mix.items(), key=lambda kv: -kv[1])[:8]]
        return {"artists": top_artists, "tracks": top_tracks, "genres": genre_mix,
                "stats": {"tracks": len(taste.tracks), "artists": len(taste.artist_weights),
                          "synced_at": services.history_mtime()}}

    # ---- intent ------------------------------------------------------------
    def parse_prompt(prompt, taste):
        client = services.spotify() if services.auth and services.logged_in() else None
        return spotify_seeds(services.parser, prompt, taste.artist_weights, client)

    @app.post("/api/intent")
    def intent(body: PromptIn) -> dict:
        i, _ = parse_prompt(body.prompt, services.taste())
        if body.length:
            i.length = body.length
        if body.discovery is not None:
            i.discovery = body.discovery
        return intent_json(i)

    # ---- jobs --------------------------------------------------------------
    @app.post("/api/playlist")
    def playlist(body: PromptIn) -> dict:
        owner = playlist_owner()

        def run(job: Job) -> dict:
            job.update(0.02, "Understanding your prompt")
            taste = services.taste()
            i, tracks = parse_prompt(body.prompt, taste)
            if body.length:
                i.length = body.length
            if body.discovery is not None:
                i.discovery = body.discovery
            job.meta["intent"] = intent_json(i)
            job.update(0.05, "Loading the ranking model")
            cat = ProgressCatalog(services.catalog, job, expected_calls(i, taste))
            lib = library()
            cands = engine.playlist(cat, services.embedder, taste, i, tuple(tracks),
                                    lib.contains if lib else None)
            if not cands:
                raise ValueError("No matches for this mix. Try another artist or move Discovery toward 50%.")
            rows = candidates_json(cands, i.discovery, True, taste, job)
            prompt = " ".join(body.prompt.split())
            if len(prompt) > 48:
                prompt = prompt[:46].rstrip() + "…"
            title = i.title or prompt[:1].upper() + prompt[1:]
            item = playlists.write(owner, title, f"The Music: {body.prompt}", rows)
            return {"intent": intent_json(i), "tracks": rows, "playlist_id": item["id"]}

        return {"job_id": jobs.submit("playlist", run).id}

    @app.post("/api/recommend")
    def recommend(body: RecommendIn) -> dict:
        owner = playlist_owner()

        def run(job: Job) -> dict:
            taste = services.taste()
            if not taste.artist_weights:
                raise RuntimeError("No listening history yet. Sync your Spotify first.")
            job.update(0.05, "Loading the ranking model")
            i = Intent(length=body.n, discovery=0.9)
            cat = ProgressCatalog(services.catalog, job, expected_calls(i, taste))
            cands = engine.recommend(cat, services.embedder, taste, body.n)
            rows = candidates_json(cands, 0.9, False, taste, job)
            item = playlists.write(owner, "For You", "Picked from your listening history by The Music",
                                   rows)
            return {"tracks": rows, "playlist_id": item["id"]}

        return {"job_id": jobs.submit("recommend", run).id}

    @app.post("/api/sync")
    def sync() -> dict:
        def run(job: Job) -> dict:
            sp = services.spotify()
            ranges = ["short_term", "medium_term", "long_term"]
            top_tracks, top_artists = {}, {}
            for n, r in enumerate(ranges):
                job.update(0.05 + 0.2 * n, f"Reading your top tracks ({r.replace('_', ' ')})")
                top_tracks[r] = sp.top_tracks(r)
                top_artists[r] = sp.top_artists(r)
            job.update(0.7, "Reading recent plays")
            recent = sp.recently_played()
            job.update(0.8, "Reading saved tracks")
            saved = sp.saved_tracks()
            profile = build_from_spotify(top_tracks, top_artists, recent, saved)
            services.save_taste(profile)
            with taste_lock:
                taste_memo.clear()
            return {"tracks": len(profile.tracks), "artists": len(profile.artist_weights),
                    "top_artists": profile.top_artists(10)}

        return {"job_id": jobs.submit("sync", run).id}

    @app.post("/api/save")
    def save(body: SaveIn) -> dict:
        def run(job: Job) -> dict:
            sp = services.spotify()
            uris, missing = [], []
            for n, t in enumerate(body.tracks):
                job.update(0.9 * n / len(body.tracks), f"Matching {t.name} on Spotify")
                uri = t.spotify_uri or sp.find_track(t.name, t.artist)
                (uris.append(uri) if uri else missing.append(f"{t.name} - {t.artist}"))
            if not uris:
                raise RuntimeError("Couldn't match any of these songs on Spotify.")
            job.update(0.95, "Creating the playlist")
            pl = sp.create_playlist(body.name, body.description, body.public)
            sp.add_items(pl["id"], uris)
            return {"url": pl["external_urls"]["spotify"], "id": pl["id"], "saved": len(uris),
                    "missing": missing}

        return {"job_id": jobs.submit("save", run).id}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown job")
        return job.to_json()

    # ---- previews ----------------------------------------------------------
    @app.get("/api/preview/{deezer_id}")
    def preview(deezer_id: int):
        fetch = getattr(services.catalog, "preview_url", None)
        if fetch is None:
            raise HTTPException(404, "Previews need the Deezer catalog")
        url = previews.get(deezer_id, fetch)
        if not url:
            raise HTTPException(404, "No preview for this track")
        return RedirectResponse(url, status_code=307)

    # ---- Spotify login -----------------------------------------------------
    @app.post("/api/login")
    def login() -> dict:
        auth = services.auth
        if auth is None:
            raise HTTPException(400, "SPOTIFY_CLIENT_ID is not set. Add it to .env first.")
        if login_state["status"] == "waiting":
            return dict(login_state)
        ready = threading.Event()

        class CapturingAuth(type(auth)):
            def _wait_for_code(self, url, state, open_browser, timeout):
                login_state["url"] = url
                ready.set()
                return super()._wait_for_code(url, state, False, timeout)

        flow = CapturingAuth(auth.client_id, auth.redirect_uri, auth.store)

        def run() -> None:
            try:
                flow.login(open_browser=False)
                services.forget_me()
                login_state.update(status="done", error=None)
            except Exception as e:
                login_state.update(status="error", error=str(e))
            finally:
                ready.set()

        login_state.update(status="waiting", error=None, url=None)
        threading.Thread(target=run, daemon=True).start()
        ready.wait(5)
        return dict(login_state)

    if warm:
        def warm_taste() -> None:
            try:
                taste_view()
            except Exception:  # best-effort; the request path will retry
                pass

        threading.Thread(target=warm_taste, daemon=True, name="warm-taste").start()

    # ---- frontend ----------------------------------------------------------
    if static_dir and (static_dir / "index.html").exists():
        static_dir = static_dir.resolve()
        app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404, "Not found")
            f = static_dir / path
            if path and f.is_file() and static_dir in f.resolve().parents:
                return FileResponse(f)
            return FileResponse(static_dir / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def missing_frontend():
            return HTMLResponse(
                "<h2>The Music API is running.</h2><p>The web UI isn't built yet. Run "
                "<code>npm --prefix frontend ci &amp;&amp; npm --prefix frontend run build</code>, "
                "then restart <code>themusic serve</code>.</p>"
            )

    return app
