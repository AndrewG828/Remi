from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .cache import Cache
from .config import Settings, load_settings
from .deezer import Deezer
from .editor import Editor
from .embed import make_embedder
from .explain import heard
from .history import TasteProfile, build_from_spotify, merge_streaming_export
from .intent import HeuristicIntentParser, LLMIntentParser
from .match import load_matcher
from .models import Candidate
from .recommender import make_recommender
from .spotify import SpotifyAuth, SpotifyClient, TokenStore
from .spotify.usage import SpotifyUsage
from .sync import quick_sync
from .web.engine import Ranking
from .web.language import understand
from .web.library import Library, account_path, exact_key, local_index, same_profile
from .web.services import SharedEncoder

app = typer.Typer(help="Remi: recommendations and prompt-to-playlist.", no_args_is_help=True)
console = Console()


def _spotify(s: Settings, cache: Cache) -> SpotifyClient:
    s.require("spotify_client_id")
    auth = SpotifyAuth(s.spotify_client_id, s.spotify_redirect_uri, TokenStore(s.token_path))
    return SpotifyClient(auth.access_token, cache, usage=SpotifyUsage(s.usage_path))


def _taste(s: Settings) -> TasteProfile:
    try:
        return TasteProfile.load(s.history_path)
    except RuntimeError:
        console.print("[yellow]No synced history; results won't be personalized. "
                      "Run `remi sync`.[/yellow]")
        return TasteProfile()


ENGINE_HELP = "auto (best trained model, else heuristic) | heuristic | als | item2vec"


def _recommender(s: Settings, catalog, taste_profile: TasteProfile, engine: str):
    try:
        rec = make_recommender(catalog, make_embedder(s.embedding_model), taste_profile, s.home, engine)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e
    console.print(f"[dim]Engine: {rec.engine}[/dim]")
    return rec


@app.command()
def login() -> None:
    """Log in to Spotify (opens a browser)."""
    s = load_settings()
    s.require("spotify_client_id")
    auth = SpotifyAuth(s.spotify_client_id, s.spotify_redirect_uri, TokenStore(s.token_path))
    auth.login()
    me = _spotify(s, Cache(s.cache_path)).me()
    console.print(f"[green]Logged in as {me.get('display_name') or me['id']}[/green]")


@app.command()
def sync(
    full: bool = typer.Option(False, "--full", help="Refresh all rankings and saved tracks."),
    export: list[Path] = typer.Option(  # noqa: B008
        None, "--export", "-e",
        help="Spotify extended streaming history JSON files (Streaming_History_Audio_*.json).",
    ),
) -> None:
    """Update plays and new saves. First sync, --export and --full rebuild the profile."""
    s = load_settings()
    sp = _spotify(s, Cache(s.cache_path))
    account = sp.me()["id"]
    owner = "spotify:" + account
    folder = account_path(s.home, account)
    library = Library.read(folder) if folder.is_dir() else None
    previous = TasteProfile.load(s.history_path) if s.history_path.exists() else TasteProfile()
    if not (full or export) and previous.tracks and same_profile(previous, owner, library):
        with console.status("Checking recent plays and new saves...") as status:
            profile = quick_sync(sp, previous, lambda _, label: status.update(label))
    else:
        ranges = ["short_term", "medium_term", "long_term"]
        with console.status("Refreshing top artists, tracks, plays and saved songs..."):
            top_tracks = {r: sp.top_tracks(r) for r in ranges}
            top_artists = {r: sp.top_artists(r) for r in ranges}
            recent = sp.recently_played()
            saved = sp.saved_tracks()
        profile = build_from_spotify(top_tracks, top_artists, recent, saved)
    profile.spotify_owner = owner
    if export:
        n = merge_streaming_export(profile, export)
        console.print(f"Merged {n} plays from your streaming history export.")
    profile.save(s.history_path)
    console.print(f"[green]Saved taste profile:[/green] {len(profile.tracks)} tracks, "
                  f"{len(profile.artist_weights)} artists.")
    console.print("Top artists: " + ", ".join(profile.top_artists(10)))


@app.command()
def taste(n: int = 20) -> None:
    """Show your taste profile's top artists."""
    p = TasteProfile.load(load_settings().history_path)
    table = Table("#", "Artist", "Weight")
    for i, (a, w) in enumerate(sorted(p.artist_weights.items(), key=lambda kv: -kv[1])[:n], 1):
        table.add_row(str(i), a, f"{w:.2f}")
    console.print(table)


@app.command()
def playlist(
    prompt: str = typer.Argument(..., help='e.g. "Don Toliver and Drake vibes, late night"'),
    length: int = typer.Option(None, "--length", "-n", help="Override number of songs."),
    save: bool = typer.Option(False, "--save", help="Create the playlist in your Spotify."),
    public: bool = typer.Option(False, "--public"),
    explain: bool = typer.Option(False, "--explain", help="Show feature scores per track."),
    engine: str = typer.Option("auto", "--engine", "-E", help=f"{ENGINE_HELP}. Only auto uses song facts."),
) -> None:
    """Build a playlist from a natural-language prompt."""
    s = load_settings()
    cache = Cache(s.cache_path)
    catalog = Deezer(cache)
    parser = (
        LLMIntentParser(s.llm_api_key, s.llm_base_url, s.llm_model)
        if s.llm_api_key and s.llm_model else HeuristicIntentParser(catalog.artist_exists)
    )
    # Naming an engine asks for its live lookups instead of the bundled song facts.
    editor = (Editor(s.llm_api_key, s.llm_base_url, s.llm_model)
              if s.llm_api_key and s.llm_model and s.llm_edit else None)
    ranking = Ranking(s.home, load_matcher if engine == "auto" else None, editor)
    with console.status("Understanding your prompt..."):
        taste_profile = _taste(s)
        intent, seeds = understand(prompt, ranking.matcher(), catalog, parser, taste_profile)
    if length:
        intent.length = length
    facts = [f"{fact['label']}: {fact['value']}" for fact in heard(intent)] or [*intent.moods, *intent.genres]
    console.print(" | ".join([*facts, f"{intent.length} songs"]), style="dim", markup=False)
    with console.status("Finding and ranking songs..."):
        if engine == "auto":
            tracks = ranking.playlist(catalog, SharedEncoder(s.embedding_model), taste_profile, intent,
                                      tuple(seeds))
        else:
            tracks = _recommender(s, catalog, taste_profile, engine).playlist(intent, tuple(seeds))
    _show(tracks, explain)
    if save:
        _save(s, cache, intent.title or prompt[:60], f"Remi: {prompt}", tracks, public)


@app.command()
def recommend(
    n: int = typer.Option(30, "--n", "-n"),
    save: bool = typer.Option(False, "--save"),
    explain: bool = typer.Option(False, "--explain"),
    engine: str = typer.Option("auto", "--engine", "-E", help=ENGINE_HELP),
) -> None:
    """New songs picked from your listening history."""
    s = load_settings()
    cache = Cache(s.cache_path)
    taste_profile = TasteProfile.load(s.history_path)
    rec = _recommender(s, Deezer(cache), taste_profile, engine)
    with console.status("Finding songs you'll like..."):
        tracks = rec.recommend(n)
    _show(tracks, explain)
    if save:
        _save(s, cache, "Remi: For You", "Picked from your listening history", tracks, False)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind address. Local mode must stay on loopback."),
    port: int = typer.Option(8000),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the UI in your browser."),
    shared_origin: str | None = typer.Option(None, help="Enable separate accounts at this HTTPS origin."),
) -> None:
    """Run the web UI at http://127.0.0.1:8000."""
    import threading
    import webbrowser

    import uvicorn

    from .web import create_app
    from .web.app import STATIC_DIR
    from .web.services import default_services

    if not (STATIC_DIR / "index.html").exists():
        console.print("[yellow]Frontend not built; serving the API only. Build it with "
                      "`npm --prefix frontend ci && npm --prefix frontend run build`.[/yellow]")
    if shared_origin:
        from .web.multiuser import create_shared_app

        url = shared_origin.rstrip("/")
        try:
            server = create_shared_app(load_settings(), url)
        except (ValueError, RuntimeError) as exc:
            raise typer.BadParameter(str(exc)) from exc
    else:
        if host not in {"127.0.0.1", "::1", "localhost"}:
            raise typer.BadParameter("Local mode requires loopback. Use --shared-origin for shared access.")
        url = f"http://{'[::1]' if host == '::1' else host}:{port}"
        server = create_app(default_services(), warm=True)
    console.print(f"[green]Remi is running at {url}[/green]  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(server, host=host, port=port, log_level="warning", access_log=not shared_origin)


def _show(tracks: list[Candidate], explain: bool) -> None:
    table = Table("#", "Track", "Artist", "Score", *(["Features"] if explain else []))
    for i, c in enumerate(tracks, 1):
        row = [str(i), c.track.name, c.track.artist, f"{c.score:.2f}"]
        if explain:
            row.append(" ".join(f"{k}={v:.2f}" for k, v in c.features.items()))
        table.add_row(*row)
    console.print(table)


def _save(s: Settings, cache: Cache, name: str, desc: str, tracks: list[Candidate],
          public: bool) -> None:
    sp = _spotify(s, cache)
    uris, missing = [], []
    local = {}
    if any(not c.track.spotify_uri for c in tracks):
        account = sp.me()["id"]
        folder = account_path(s.home, account)
        library = Library.read(folder) if folder.is_dir() else None
        profile = TasteProfile.load(s.history_path) if s.history_path.exists() else TasteProfile()
        local = local_index(profile, "spotify:" + account, library)
    with console.status("Matching songs on Spotify..."):
        songs = [(c.track.name, c.track.artist) for c in tracks]
        known = [c.track.spotify_uri or local.get(exact_key(*song))
                 for c, song in zip(tracks, songs, strict=True)]
        found = sp.find_tracks([song for song, uri in zip(songs, known, strict=True) if not uri])
        for (title, artist), uri in zip(songs, known, strict=True):
            uri = uri or next(found)
            (uris.append(uri) if uri else missing.append(f"{title} - {artist}"))
    if not uris:
        console.print("[red]Couldn't match any songs on Spotify.[/red]")
        raise typer.Exit(1)
    pl = sp.create_playlist(name, desc, public)
    sp.add_items(pl["id"], uris)
    console.print(f"[green]Saved {len(uris)} songs:[/green] {pl['external_urls']['spotify']}")
    if missing:
        console.print(f"[yellow]Not found on Spotify ({len(missing)}):[/yellow] " + "; ".join(missing))


# ---- M2: training data, models, offline eval ---------------------------------

@app.command()
def collect(
    playlists: int = typer.Option(3000, "--playlists", "-p", help="Total playlists to have on disk."),
    per_query: int = typer.Option(50, "--per-query", help="Playlists fetched per search phrase."),
) -> None:
    """Gather Deezer user playlists (co-occurrence training data). Resumable."""
    from .collect import PlaylistCollector, seed_queries
    from .itemmodel import data_dir

    s = load_settings()
    out = data_dir(s.home) / "playlists.jsonl"
    queries = seed_queries(TasteProfile())
    collector = PlaylistCollector(Deezer(Cache(s.cache_path)), out, per_query=per_query)
    from rich.progress import Progress

    with Progress(console=console) as bar:
        task = bar.add_task("Collecting playlists", total=playlists)

        def progress(have: int, total: int, label: str) -> None:
            bar.update(task, completed=have, description=label[:40])

        new = collector.run(queries, max_playlists=playlists, progress=progress)
    console.print(f"[green]Collected {new} new playlists[/green] -> {out}")


def _playlists(s: Settings):
    from .collect import read_playlists
    from .itemmodel import data_dir

    path = data_dir(s.home) / "playlists.jsonl"
    pls = read_playlists(path)
    if not pls:
        console.print(f"[red]No playlists at {path}. Run `remi collect` first.[/red]")
        raise typer.Exit(1)
    return pls


@app.command()
def train(
    engine: str = typer.Option("all", "--engine", "-E", help="all | als | item2vec"),
) -> None:
    """Train on collected playlists only, never the synced Spotify library."""
    import json

    from .als import save_als, train_als
    from .item2vec import train_item2vec
    from .itemmodel import BLEND, models_dir

    s = load_settings()
    corpus = _playlists(s)
    root = models_dir(s.home)
    # Settings tuned by `remi eval`, if it has been run.
    report = json.loads((root / "eval.json").read_text()) if (root / "eval.json").exists() else {}
    tuned = report.get("anchor_p", {})
    if engine in ("all", "als"):
        with console.status("Training ALS..."):
            m = train_als(corpus, log=console.log)
        m.item_model.info["anchor_p"] = tuned.get("als", 3.0)
        m.item_model.info["blend"] = report.get("blend", BLEND)
        save_als(m, root / "als")
        console.print(f"[green]ALS[/green]: {len(m.item_model)} songs -> {root / 'als'}")
    if engine in ("all", "item2vec"):
        with console.status("Training item2vec..."):
            m2 = train_item2vec(corpus, log=console.log)
        m2.info["anchor_p"] = tuned.get("item2vec", 3.0)
        m2.save(root / "item2vec")
        console.print(f"[green]item2vec[/green]: {len(m2)} songs -> {root / 'item2vec'}")


@app.command(name="eval-prompts")
def eval_prompts() -> None:
    """Check prompt relevance and Discovery against a synthetic offline catalog; prints JSON."""
    import json

    from .prompt_eval import run_prompt_eval

    typer.echo(json.dumps(run_prompt_eval(), indent=2))


@app.command(name="eval")
def eval_cmd() -> None:
    """Offline evaluation of every engine; writes REMI_HOME/models/eval.json."""
    import json

    from .evaluate import METRIC_COLS, EvalConfig, run_eval, table_rows
    from .itemmodel import models_dir

    s = load_settings()
    pls = _playlists(s)
    res = run_eval(pls, None, EvalConfig(), log=console.log)
    out = models_dir(s.home) / "eval.json"
    out.write_text(json.dumps(res, indent=1))
    counts = res["continuation"]["_n"]
    console.print(f"Catalog coverage: {counts['in_vocab']}/{counts['total_tracks']} test track entries; "
                  f"{counts['playlists']}/{counts['total_playlists']} playlists scored.")
    titles = {
        "continuation": f"Playlist continuation ({res['continuation']['_n']['playlists']} test playlists)",
        "discovery": f"Unseen artists ({res['discovery']['_n']['playlists']} playlists)",
    }
    for task, title in titles.items():
        rows = table_rows(res, task)
        if not rows:
            continue
        table = Table("engine", *METRIC_COLS, title=title)
        for r in rows:
            table.add_row(*r)
        console.print(table)
    console.print(f"multi-anchor p={res['anchor_p']}, best engine on val: {res['default_engine']}, "
                  f"hybrid {res['best_hybrid']}. Full results: {out}")


if __name__ == "__main__":
    app()
