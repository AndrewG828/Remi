"""FastAPI backend for the local web UI (`remi serve`)."""

from __future__ import annotations

import threading
import time
from copy import deepcopy
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..config import load_settings
from ..explain import heard
from ..followup import ARROW, extend, resize, same
from ..models import Candidate, Intent, Track, norm
from ..spotify.usage import SpotifyUsage
from . import engine, eval_ranker, language, prompt_match, search
from .evaluations import Evaluations, Replay, Vote
from .feedback import Feedback, register_feedback
from .jobs import Job, JobManager
from .library import Library, account_path, local_index
from .playlists import PlaylistStore
from .services import PreviewCache, ProgressCatalog, Services
from .spotify_actions import SaveTrack, match_tracks, register_spotify_actions
from .sync_routes import register_sync_routes

STATIC_DIR = Path(__file__).parent / "static"


ArtistName = Annotated[str, Field(min_length=1, max_length=500, pattern=r"\S")]


class SearchPick(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=1000)
    artist: ArtistName
    deezer_id: int | None = Field(default=None, gt=0)
    spotify_uri: str | None = Field(default=None, max_length=128)
    image_url: str | None = Field(default=None, max_length=2048)


class Starters(BaseModel):
    has_direction: bool = False
    starter_artists: list[ArtistName] = Field(default_factory=list, max_length=5)
    starter_tracks: list[SearchPick] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def merge_artists(self):
        names = {}
        for name in [*self.starter_artists, *(t.artist for t in self.starter_tracks)]:
            names.setdefault(name.strip().casefold(), name.strip())
        if len(names) > 5:
            raise ValueError("Choose up to five artists.")
        self.starter_artists = list(names.values())
        return self

    def picks(self) -> tuple[Track, ...]:
        unique = {}
        for pick in self.starter_tracks:
            song = Track(**pick.model_dump())
            unique.setdefault(song.key, song)
        return tuple(unique.values())


class PromptIn(Starters):
    prompt: str = Field(min_length=1, max_length=500)
    length: int | None = Field(default=None, ge=5, le=100)
    discovery: float | None = Field(default=None, ge=0.0, le=1.0)


class RecommendIn(BaseModel):
    n: int = Field(default=30, ge=5, le=100)
    recent_keys: list[Annotated[str, Field(max_length=2000)]] = Field(default_factory=list, max_length=300)
    current_keys: list[Annotated[str, Field(max_length=2000)]] = Field(default_factory=list, max_length=100)


class LocalTrack(SaveTrack, extra="allow"):
    """Keep the full candidate, including scores and explanations."""

    key: str


class RefreshIn(Starters):
    tracks: list[LocalTrack] = Field(min_length=1, max_length=100)
    prompt: str | None = Field(default=None, max_length=500)
    # What to change about the mix, in words. Songs that still fit may stay.
    change: str | None = Field(default=None, min_length=1, max_length=200)
    discovery: float = Field(default=0.5, ge=0, le=1)


class ArtworkIn(BaseModel):
    id: str | None = None
    tracks: list[LocalTrack] = Field(min_length=1, max_length=6)


class PlaylistIn(BaseModel):
    discovery: float | None = Field(default=None, ge=0, le=1)
    id: str | None = None
    title: str = Field(max_length=500)
    description: str = Field(max_length=1000)
    tracks: list[LocalTrack] = Field(max_length=100)
    saved: bool


class SaveIn(BaseModel):
    id: str | None = None
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=300)
    public: bool = False
    tracks: list[SaveTrack] = Field(min_length=1, max_length=100)


def intent_json(i: Intent) -> dict:
    data = asdict(i)
    data["reference_tracks"] = [{"name": t.name, "artist": t.artist} for t in i.reference_tracks]
    data["heard"] = heard(i)
    return data


def track_json(t: Track) -> dict:
    return {"key": t.key, "name": t.name, "artist": t.artist, "image_url": t.image_url,
            "deezer_id": t.deezer_id, "spotify_uri": t.spotify_uri, "has_preview": bool(t.deezer_id)}


def create_app(services: Services, jobs: JobManager | None = None,
               static_dir: Path | None = STATIC_DIR, warm: bool = False, *,
               shared: bool = False) -> FastAPI:
    """Build the app. `warm=True` precomputes the taste view in the background so the
    first visit to "Your taste" doesn't wait on ~50 cold Deezer lookups."""
    app = FastAPI(title="Remi Music", docs_url="/api/docs",
                  openapi_url=None if shared else "/api/openapi.json")
    jobs = jobs or JobManager()
    previews = PreviewCache()
    usage = getattr(services, "usage", None) or SpotifyUsage()
    home = services.library_home or load_settings().home
    playlists = PlaylistStore(home)
    evaluations = Evaluations(home)
    ranking = engine.Ranking(home, getattr(services, "matcher", None), getattr(services, "editor", None))
    app.state.ranking = ranking
    login_state: dict[str, Any] = {"status": "idle", "error": None, "url": None}
    app.state.services, app.state.jobs = services, jobs

    # ---- helpers ---------------------------------------------------------
    library_cache: dict[str, Library] = {}

    def library(account: str | None = None) -> Library | None:
        if not services.library_home or not services.logged_in():
            return None
        try:
            account = account or (services.me() or {}).get("id")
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

    @lru_cache(maxsize=1)
    def search_index(account: str | None, history_version: float | None, playlist_version: int):
        owner = f"spotify:{account}" if account else "guest"
        return search.build_index(owner, services.taste() if account else None,
                                  library(account) if account else None, playlists.list_for(owner))

    @app.get("/api/search")
    def search_music(response: Response, q: Annotated[str, Query(max_length=200)] = "",
                     scope: Literal["library", "catalog"] = "library",
                     kind: Literal["all", "tracks", "artists"] = "all") -> dict:
        response.headers["Cache-Control"] = "private, no-store"
        query = " ".join(q.split())
        if not query or (scope != "catalog" and not search.fold(query)):
            return search.empty()
        if scope == "catalog":
            try:
                tracks, artists = services.catalog.search(query, limit=search.LIMIT, kind=kind)
            except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                raise HTTPException(502, "Catalog search unavailable. Try again later.") from exc
            return {"tracks": [track_json(t) for t in tracks], "artists": artists, "playlists": []}

        account = None
        if services.logged_in():
            account = services.cached_account()
            if not account:  # Never probe Spotify or fall back to a different owner's data.
                return search.empty()
        index = search_index(account, services.history_mtime(), playlists.path.stat().st_mtime_ns)
        results = search.lookup(index, query)
        results["tracks"] = [track_json(t) for t in results["tracks"]]
        return results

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

    def local_matches(owner: str) -> dict:
        if owner == "guest" or playlist_owner() != owner:
            raise RuntimeError("Connect the correct Spotify account before continuing.")
        return local_index(services.taste(), owner, library())

    register_spotify_actions(app, services, jobs, playlists, playlist_owner, local_matches)
    feedback = Feedback(home)
    register_feedback(app, feedback, playlist_owner)

    @app.get("/api/spotify-usage")
    def spotify_usage(response: Response) -> dict:
        response.headers["Cache-Control"] = "private, no-store"
        return usage.summary()

    @app.get("/api/playlists")
    def list_playlists(response: Response, playlist_id: str | None = None) -> list[dict]:
        response.headers["Cache-Control"] = "private, no-store"
        return playlists.list_for(playlist_owner(), playlist_id)

    @app.post("/api/playlists")
    def write_playlist(body: PlaylistIn) -> dict:
        tracks = [track.model_dump(exclude_unset=True) for track in body.tracks]
        result = playlists.write(playlist_owner(), body.title, body.description, tracks,
                                 body.saved, body.id, body.discovery)
        if result is None:
            raise HTTPException(404, "Unknown playlist")
        return playlists.list_for(playlist_owner(), result["id"])[0]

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

    @app.post("/api/artwork")
    def artwork(body: ArtworkIn) -> dict:
        owner = playlist_owner()
        result = {}
        for t in body.tracks:
            track = Track(t.name, t.artist, t.spotify_uri, image_url=getattr(t, "image_url", None),
                          deezer_id=getattr(t, "deezer_id", None))
            if track.key != t.key:
                continue
            enrich(track)
            result[t.key] = {"image_url": track.image_url, "deezer_id": track.deezer_id,
                             "has_preview": bool(track.deezer_id)}
        if body.id:
            playlists.enrich(owner, body.id, result)
        return result

    def candidates_json(cands: list[Candidate], discovery: float, prompt_mode: bool, taste,
                        job: Job) -> list[dict]:
        lib = library()
        out = []
        weights = ranking.weights()
        job.update(0.94, "Arranging your mix")
        for c in cands:
            out.append({
                **track_json(c.track),
                "feedback_key": c.track.feedback_key,
                "score": round(c.score, 3),
                "features": {k: round(v, 3) for k, v in c.features.items()},
                "contributions": engine.contributions(c, discovery, prompt_mode, weights),
                "sources": sorted(c.sources),
                "tags": c.track.tags[:6],
                "fits": c.fits,
                "known": taste.knows(c.track) or bool(lib and lib.contains(c.track)),
            })
        return out

    def expected_calls(intent: Intent, taste) -> dict[str, int]:
        cfg = ranking.build_recommender(services.catalog, services.embedder, taste).cfg
        tags = len(intent.moods) + len(intent.genres)
        return {
            "similar": len(intent.seed_artists) + min(cfg.taste_artists, len(taste.artist_weights)),
            "top": cfg.max_artists,
            "mood": tags * (1 + min(len(intent.seed_artists), 3)),
            "tags": 80,
        }

    # ---- status & taste ----------------------------------------------------
    # Focus polls share one disk read, not the full profile or any session state.
    status_lock = threading.Lock()
    status_memo: dict[tuple, dict] = {}

    def profile_stats(logged_in: bool, account: str | None) -> dict:
        with status_lock:
            version = services.history_mtime()
            key = (logged_in, account, version)
            if key in status_memo:
                return status_memo[key]
            status_memo.clear()
            taste = services.taste()
            stats = {"tracks": len(taste.tracks), "artists": len(taste.artist_weights),
                     "synced_at": version}
            # Don't pin a missing-history fallback or share an unidentified login.
            if version is not None and (account or not logged_in) and (taste.tracks or taste.artist_weights):
                status_memo[key] = stats
            return stats

    @app.get("/api/status")
    def status(request: Request) -> dict:
        user, user_error = None, None
        try:
            me = services.me()
            if me:
                images = me.get("images") or []
                user = {"id": me.get("id"), "name": me.get("display_name") or me.get("id"),
                        "image": images[0]["url"] if images else None}
        except Exception as e:
            user_error = str(e)
        logged_in = services.logged_in()
        return {
            "engine": ranking.engine_name(),
            "catalog": type(services.catalog).__name__.lower(),
            "llm_parser": services.llm,
            **({"multi_user": True, "session_tag": request.state.session_tag} if shared else {}),
            "guest": shared and request.state.session.account.guest,
            "spotify_configured": services.auth is not None,
            "logged_in": logged_in,
            "user": user,
            "user_error": user_error,
            "login": dict(login_state),
            "profile": profile_stats(logged_in, user["id"] if user else None),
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
    parsed: dict[tuple, tuple] = {}
    parse_lock = threading.Lock()

    def parse_text(prompt, taste):
        key = (playlist_owner(), prompt, *taste_fingerprint(taste))
        with parse_lock:
            cached = parsed.get(key)
            if cached and time.monotonic() - cached[0] < 300:
                return deepcopy(cached[1])

        i, tracks = language.understand(prompt, ranking.matcher(), services.catalog, services.parser, taste)
        if prompt_match.has_direction(i):
            with parse_lock:
                if len(parsed) >= 16:
                    parsed.pop(next(iter(parsed)))
                parsed[key] = (time.monotonic(), deepcopy((i, tracks)))
        return i, tracks

    def parse_prompt(body, taste):
        names = body.starter_artists
        if not names:
            return parse_text(body.prompt, taste)
        # Only interpret the listener's direction, never the generated chip labels.
        i, tracks = (parse_text(body.prompt, taste) if body.has_direction else
                     (language.picked(body.prompt, names, ranking.matcher(), services.catalog, taste), []))
        excluded = {norm(a) for a in i.exclude_artists}
        artists = {}
        for artist in [*names, *i.seed_artists]:
            if norm(artist) not in excluded:
                artists.setdefault(artist.casefold(), artist)
        i.seed_artists = list(artists.values())
        refs = {}
        for t in [*body.picks(), *i.reference_tracks]:
            if norm(t.artist) not in excluded:
                refs.setdefault(t.feedback_key, t)
        i.reference_tracks = list(refs.values())[:5]
        title = " & ".join(i.seed_artists)
        if title and not i.title:
            i.title = (title[:53].rstrip() + "…" if len(title) > 56 else title) + " mix"
        return i, tracks

    @app.post("/api/intent")
    def intent(body: PromptIn) -> dict:
        i, _ = parse_prompt(body, services.taste())
        if body.length:
            i.length = body.length
        if body.discovery is not None:
            i.discovery = body.discovery
        return intent_json(i)

    # ---- jobs --------------------------------------------------------------
    def remaining_slots(intent, pinned, taste, lib):
        """Pins take precedence. Apply the discovery target to the whole mix."""
        if not pinned:
            return intent
        remaining = intent.length - len(pinned)
        fresh = sum(not (taste.knows(t) or (lib and lib.contains(t))) for t in pinned)
        target = int(intent.length * intent.discovery + 0.5)
        ratio = (target - fresh) / remaining if remaining else 0
        return replace(intent, length=remaining, discovery=max(0.0, min(1.0, ratio)))

    @app.get("/api/evals")
    def eval_history(response: Response):
        response.headers["Cache-Control"] = "private, no-store"
        return evaluations.history(playlist_owner())

    @app.post("/api/evals/vote")
    def eval_vote(body: Vote):
        return evaluations.vote(playlist_owner(), body)

    @app.post("/api/evals")
    def compare_mixes(body: Replay | PromptIn):
        owner = playlist_owner()
        if isinstance(body, Replay):
            body = PromptIn.model_validate(evaluations.replay(owner, body.replay_id))

        def run(job: Job):
            job.update(0.02, "Understanding your prompt")
            taste = services.taste()
            i, seeds = parse_prompt(body, taste)
            if not prompt_match.has_direction(i) and not (
                taste.artist_weights and prompt_match.personal_request(i)
            ):
                raise ValueError("Try naming a song, artist or mood to compare.")
            # Compare recommendations only. Search picks inform both sides but
            # never count as songs the algorithm found or inflate keep rates.
            i.length = min(10, body.length or i.length)
            if body.discovery is not None:
                i.discovery = body.discovery
            cat = ProgressCatalog(services.catalog, job, expected_calls(i, taste))
            rec = ranking.build_recommender(cat, services.embedder, taste)
            rec.cfg.strict_mix = True
            lib = library()
            sides = eval_ranker.compare(rec, i, tuple(seeds), lib.contains if lib else None,
                                        pinned=body.picks(), less_keys=feedback.keys(owner))
            job.update(0.95, "Preparing your blind comparison")
            # No scores, sources, feature weights or algorithm labels before the vote.
            rows = [[track_json(c.track) for c in side] for side in sides]
            settings = dict(body.model_dump(), length=i.length, discovery=i.discovery)
            return evaluations.create(owner, settings, ranking.engine_name(), *rows)

        return {"job_id": jobs.submit("eval", run).id}

    @app.post("/api/playlist")
    def playlist(body: PromptIn) -> dict:
        owner = playlist_owner()

        def run(job: Job) -> dict:
            job.update(0.02, "Understanding your prompt")
            taste = services.taste()
            i, tracks = parse_prompt(body, taste)
            if body.length:
                i.length = body.length
            if body.discovery is not None:
                i.discovery = body.discovery
            job.meta["intent"] = intent_json(i)
            if not prompt_match.has_direction(i) and not (
                taste.artist_weights and prompt_match.personal_request(i)
            ):
                job.meta["needs_match"] = True
                raise ValueError("I couldn’t match that request. Try choosing a song or artist in Search.")
            job.update(0.05, "Loading the ranking model")
            cat = ProgressCatalog(services.catalog, job, expected_calls(i, taste))
            lib = library()
            picks = tuple(t for t in body.picks() if t in i.reference_tracks)
            slots = remaining_slots(i, picks, taste, lib)
            cands = ranking.playlist(cat, services.embedder, taste, slots, tuple(tracks),
                                    lib.contains if lib else None, pool_key=owner, pinned=picks,
                                    less_keys=feedback.keys(owner), library=lib.tracks if lib else ())
            cands = [Candidate(t, sources={"search"}) for t in picks] + cands
            if not cands:
                job.meta["needs_match"] = True
                raise ValueError("No matches for this mix. Try another artist or move Discovery toward 50%.")
            rows = candidates_json(cands, slots.discovery, True, taste, job)
            for row in rows[:len(picks)]:
                row["pinned"] = True
            prompt = " ".join(body.prompt.split(ARROW)[0].split())
            if len(prompt) > 48:
                prompt = prompt[:46].rstrip() + "…"
            title = i.title or prompt[:1].upper() + prompt[1:]
            item = playlists.write(owner, title, f"Remi: {body.prompt}", rows,
                                   discovery=i.discovery, starter_artists=body.starter_artists,
                                   starter_tracks=[t.model_dump() for t in body.starter_tracks],
                                   has_direction=body.has_direction)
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
            cands = ranking.recommend(cat, services.embedder, taste, body.n,
                                      current_keys=tuple(body.current_keys),
                                      recent_keys=tuple(body.recent_keys),
                                      less_keys=feedback.keys(owner))
            rows = candidates_json(cands, 0.9, False, taste, job)
            # Visiting For You can generate the same mix repeatedly. Only explicit
            # saves should persist it or consume a slot in playlist history.
            return {"tracks": rows}

        return {"job_id": jobs.submit("recommend", run).id}

    @app.post("/api/refresh")
    def refresh(body: RefreshIn) -> dict:
        owner = playlist_owner()

        def revise(job: Job, taste, lib, pinned: list[Track], old: tuple[str, ...]) -> dict:
            """Read the change as part of the request. Unpinned songs that still fit may stay."""
            prompt = extend(body.prompt, body.change)
            if len(prompt) > 500:
                raise ValueError("That's a lot of changes for one mix. Start a new one instead.")
            stay = [Track(t.name, t.artist, t.spotify_uri) for t in body.tracks if t.key in old]
            before, _ = parse_prompt(body, taste)
            i, seeds = parse_prompt(body.model_copy(update={"prompt": prompt}), taste)
            if same(before, i):
                raise ValueError("I couldn't tell what to change. Try a mood, artist, genre or year, "
                                 "like “more upbeat”, “no Drake” or “90s instead”.")
            count = resize(body.change, len(body.tracks))
            if not count:
                count = i.length if i.facets.minutes != before.facets.minutes else len(body.tracks)
            i.length = max(count, len(pinned) + 1)
            if i.discovery == before.discovery:
                i.discovery = body.discovery
            slots = remaining_slots(i, pinned, taste, lib)
            cat = ProgressCatalog(services.catalog, job, expected_calls(i, taste))
            cands = ranking.playlist(cat, services.embedder, taste, slots, tuple(seeds),
                                     lib.contains if lib else None, pool_key=owner, pinned=tuple(pinned),
                                     less_keys=feedback.keys(owner), library=lib.tracks if lib else (),
                                     stay=stay)
            if not cands:
                raise ValueError("Nothing matches with that change. Try something a little different.")
            tracks = candidates_json(cands, slots.discovery, True, taste, job)
            for k, t in enumerate(body.tracks):
                if getattr(t, "pinned", False):
                    tracks.insert(k, t.model_dump(exclude_unset=True))
            return {"tracks": tracks, "prompt": prompt, "intent": intent_json(i)}

        def run(job: Job) -> dict:
            job.update(0.05, "Changing your mix" if body.change else "Keeping your pinned songs")
            taste = services.taste()
            pinned = [Track(t.name, t.artist, t.spotify_uri) for t in body.tracks
                      if getattr(t, "pinned", False)]
            old = tuple(t.key for t in body.tracks if not getattr(t, "pinned", False))
            if not old:
                raise ValueError("Unpin a song to refresh this mix.")
            lib = library()
            if body.change and body.prompt:
                return revise(job, taste, lib, pinned, old)
            if body.prompt:
                i, seeds = parse_prompt(body, taste)
                i.length, i.discovery = len(body.tracks), body.discovery
                i = remaining_slots(i, pinned, taste, lib)
                cat = ProgressCatalog(services.catalog, job, expected_calls(i, taste))
                cands = ranking.playlist(cat, services.embedder, taste, i, tuple(seeds),
                                        lib.contains if lib else None, pool_key=owner,
                                        pinned=tuple(pinned), exclude_keys=old,
                                        less_keys=feedback.keys(owner), library=lib.tracks if lib else ())
            else:
                i = Intent(length=len(old), discovery=0.9)
                cat = ProgressCatalog(services.catalog, job, expected_calls(i, taste))
                pool = ranking.recommend(cat, services.embedder, taste, 2 * len(body.tracks),
                                         current_keys=old, less_keys=feedback.keys(owner))
                keep = {t.key for t in pinned}
                cands = sorted((c for c in pool if c.track.key not in keep),
                               key=lambda c: c.track.key in old)[:len(old)]
            rows = candidates_json(cands, i.discovery, bool(body.prompt), taste, job)
            if not any(r["key"] not in old for r in rows):
                raise ValueError("No more matches. Try a different discovery setting.")
            # Never displace a pin or silently drop a slot when the catalog runs short.
            if len(rows) < len(old):
                raise ValueError("Not enough matches to fill this mix. Try pinning more songs.")
            replacements = iter(rows)
            return {"tracks": [t.model_dump(exclude_unset=True) if getattr(t, "pinned", False)
                               else next(replacements) for t in body.tracks]}

        return {"job_id": jobs.submit("refresh", run).id}

    def invalidate_caches() -> None:
        with status_lock:
            status_memo.clear()
        search_index.cache_clear()
        ranking.clear_pools()
        with parse_lock:
            parsed.clear()
        with taste_lock:
            taste_memo.clear()

    register_sync_routes(app, services, jobs, usage, playlist_owner, library, invalidate_caches)

    @app.post("/api/save")
    def save(body: SaveIn) -> dict:
        owner = playlist_owner()

        def run(job: Job) -> dict:
            if body.id:
                if not playlists.list_for(owner, body.id):
                    raise ValueError("This playlist is no longer available.")
                if playlists.get_link(owner, body.id):
                    raise ValueError("Already linked to Spotify. Reopen this mix to update it.")
            sp = services.spotify()
            uris, missing = match_tracks(sp, job, body.tracks, local_matches(owner))
            if not uris:
                raise RuntimeError("Couldn't match any of these songs on Spotify.")
            if playlist_owner() != owner:
                raise RuntimeError("Spotify account changed. Reload before saving.")
            job.update(0.95, "Creating the playlist")
            pl = sp.create_playlist(body.name, body.description, body.public)
            try:
                snapshot = sp.add_items(pl["id"], uris)
            except (httpx.HTTPError, RuntimeError) as e:
                # Keep hold of the playlist that now exists, so a retry fills it instead of making another.
                if not (body.id and pl.get("snapshot_id")):
                    raise
                playlists.set_link(owner, body.id, pl["id"], pl["external_urls"]["spotify"],
                                   pl["snapshot_id"])
                raise RuntimeError(f"The playlist is on Spotify but its songs aren't yet. {e} "
                                   "Then use Update Spotify to add them.") from e
            if body.id and snapshot:
                playlists.set_link(owner, body.id, pl["id"], pl["external_urls"]["spotify"], snapshot)
            return {"url": pl["external_urls"]["spotify"], "id": pl["id"], "saved": len(uris),
                    "missing": missing, "snapshot": snapshot}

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

    if not shared:
        app.post("/api/login")(login)

    if warm:
        def warm_up() -> None:
            for load in (ranking.matcher, taste_view):
                try:
                    load()
                except Exception:  # best-effort; the request path will retry
                    pass

        threading.Thread(target=warm_up, daemon=True, name="warm-up").start()

    mount_frontend(app, static_dir)
    return app


def mount_frontend(app: FastAPI, static_dir: Path | None = STATIC_DIR) -> None:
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
                "<h2>Remi API is running.</h2><p>The web UI isn't built yet. Run "
                "<code>npm --prefix frontend ci &amp;&amp; npm --prefix frontend run build</code>, "
                "then restart <code>remi serve</code>.</p>"
            )
