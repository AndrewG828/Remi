"""Dependencies for the web app, bundled so tests can swap in fakes."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..cache import Cache
from ..config import Settings, load_settings
from ..deezer import Deezer
from ..editor import Editor
from ..embed import Embedder, make_embedder
from ..history import TasteProfile
from ..intent import HeuristicIntentParser, LLMIntentParser
from ..match import Matcher, load_matcher
from ..models import Track
from ..spotify import SpotifyAuth, SpotifyClient, TokenStore
from ..spotify.usage import SpotifyRateLimit, SpotifyUsage
from .jobs import Job


class SharedEncoder:
    """Load one pretrained text model per server, on first use, without caching user inputs."""

    def __init__(self, name: str):
        self.name = name
        self._model: Embedder | None = None
        self._lock = threading.Lock()

    def encode(self, texts: list[str]):
        # A transformer can change its device/eval state during inference. Do not
        # overlap calls, but keep ranking, catalog I/O and sync outside this lock.
        with self._lock:
            if self._model is None:
                self._model = make_embedder(self.name)
            return self._model.encode(texts)


@dataclass
class Services:
    catalog: Any
    load_taste: Callable[[], TasteProfile]
    save_taste: Callable[[TasteProfile], None]
    spotify: Callable[[], SpotifyClient]  # raises RuntimeError when not logged in
    parser: Any  # .parse(prompt) -> Intent
    embedder_factory: Callable[[], Embedder]
    logged_in: Callable[[], bool] = lambda: False
    auth: SpotifyAuth | None = None
    history_mtime: Callable[[], float | None] = lambda: None
    llm: bool = False
    library_home: Path | None = None
    usage: SpotifyUsage | None = None
    # Loads the bundled song facts. Without them, mixes come from live catalog lookups.
    matcher: Callable[[], Matcher | None] = lambda: None
    editor: Editor | None = None  # picks the final songs, when the host configured an LLM
    _me_lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _embedder: Embedder | None = field(default=None, repr=False)
    _me: dict | None = field(default=None, repr=False)
    _me_error: tuple[str, float] | None = field(default=None, repr=False)
    me_error_ttl: float = 60.0

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = self.embedder_factory()
        return self._embedder

    def me(self) -> dict | None:
        """The Spotify profile, cached. Failures are cached briefly too, so a broken
        token or a Spotify outage doesn't turn every /api/status poll into a request."""
        # Concurrent page loads should share a single account check. A 429 has
        # its own durable deadline and must not be retried on the 60s timer.
        with self._me_lock:
            if self._me is not None or not self.logged_in():
                return self._me
            if self._me_error and time.time() < self._me_error[1]:
                raise RuntimeError(self._me_error[0])
            try:
                self._me = self.spotify().me()
            except SpotifyRateLimit as e:
                self._me_error = (str(e), e.retry_at)
                raise
            except Exception as e:
                self._me_error = (str(e), time.time() + self.me_error_ttl)
                raise
            self._me_error = None
            return self._me

    def cached_account(self) -> str | None:
        """Background sync must not probe Spotify to establish readiness."""
        with self._me_lock:
            return (self._me or {}).get("id")

    def forget_me(self) -> None:
        with self._me_lock:
            self._me = None
            self._me_error = None

    def taste(self) -> TasteProfile:
        try:
            return self.load_taste()
        except RuntimeError:
            return TasteProfile()


def default_services(settings: Settings | None = None, *, usage: SpotifyUsage | None = None,
                     token_store: TokenStore | None = None, encoder: Embedder | None = None) -> Services:
    """Keep account data under settings.home, optionally sharing the API budget."""
    s = settings or load_settings()
    s.home.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache = Cache(s.cache_path)
    if usage is None:
        usage = SpotifyUsage(s.usage_path)
    catalog = Deezer(cache)
    parser = (LLMIntentParser(s.llm_api_key, s.llm_base_url, s.llm_model)
              if s.llm_api_key and s.llm_model else HeuristicIntentParser(catalog.artist_exists))
    store = token_store if token_store is not None else TokenStore(s.token_path)
    auth = (SpotifyAuth(s.spotify_client_id, s.spotify_redirect_uri, store)
            if s.spotify_client_id else None)

    def spotify() -> SpotifyClient:
        if auth is None:
            raise RuntimeError("SPOTIFY_CLIENT_ID is not set. Add it to .env (see .env.example).")
        return SpotifyClient(auth.access_token, cache, usage=usage)

    return Services(
        _embedder=encoder,
        usage=usage,
        library_home=s.home,
        catalog=catalog,
        load_taste=lambda: TasteProfile.load(s.history_path),
        save_taste=lambda p: p.save(s.history_path),
        spotify=spotify,
        parser=parser,
        embedder_factory=lambda: SharedEncoder(s.embedding_model),
        logged_in=lambda: store.load() is not None if token_store is not None else s.token_path.exists(),
        auth=auth,
        history_mtime=lambda: s.history_path.stat().st_mtime if s.history_path.exists() else None,
        llm=bool(s.llm_api_key and s.llm_model),
        editor=(Editor(s.llm_api_key, s.llm_base_url, s.llm_model)
                if s.llm_api_key and s.llm_model and s.llm_edit else None),
        matcher=load_matcher,
    )


class ProgressCatalog:
    """Wraps a catalog and turns its calls into job progress messages.

    The recommender doesn't report progress itself, so we estimate it from how
    many catalog calls of each kind have happened against the expected totals.
    """

    # (stage, share of the progress bar)
    STAGES = {"similar": 0.25, "top": 0.35, "mood": 0.2, "tags": 0.2}

    def __init__(self, inner: Any, job: Job, expected: dict[str, int], start: float = 0.05,
                 span: float = 0.85):
        self._inner = inner
        self._job = job
        self._expected = {k: max(v, 1) for k, v in expected.items()}
        self._done = dict.fromkeys(self.STAGES, 0)
        self._start, self._span = start, span

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def note(self, progress: float, message: str) -> None:
        """Say what is happening between catalog calls."""
        self._job.update(progress, message)

    def _tick(self, stage: str, message: str) -> None:
        self._done[stage] += 1
        frac = sum(self.STAGES[k] * min(self._done[k] / self._expected.get(k, 1), 1.0)
                   for k in self.STAGES)
        self._job.update(self._start + self._span * frac, message)

    def similar_artists(self, artist: str, limit: int = 20):
        self._tick("similar", f"Finding artists close to {artist}")
        return self._inner.similar_artists(artist, limit=limit)

    def artist_top_tracks(self, artist: str, limit: int = 10) -> list[Track]:
        self._tick("top", f"Pulling top tracks from {artist}")
        return self._inner.artist_top_tracks(artist, limit=limit)

    def tag_top_tracks(self, tag: str, limit: int = 60) -> list[Track]:
        self._tick("mood", f"Reading \u201c{tag}\u201d playlists")
        return self._inner.tag_top_tracks(tag, limit=limit)

    def artist_tags(self, artist: str, limit: int = 5) -> list[str]:
        self._tick("tags", f"Tagging {artist}")
        return self._inner.artist_tags(artist, limit=limit)

    def track_tags(self, artist: str, track: str, limit: int = 12) -> list[str]:
        return self._inner.track_tags(artist, track, limit=limit)


class PreviewCache:
    """Deezer preview URLs are signed and expire after a few hours; keep fresh ones briefly."""

    def __init__(self, ttl: float = 1800):
        self.ttl = ttl
        self._urls: dict[int, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def get(self, track_id: int, fetch: Callable[[int], str | None]) -> str | None:
        with self._lock:
            hit = self._urls.get(track_id)
            if hit and time.time() - hit[1] < self.ttl:
                return hit[0]
        url = fetch(track_id)
        if url:
            with self._lock:
                self._urls[track_id] = (url, time.time())
        return url
