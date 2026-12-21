from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .cache import Cache
from .config import Settings, load_settings
from .deezer import Deezer
from .embed import make_embedder
from .history import TasteProfile, build_from_spotify, merge_streaming_export
from .intent import HeuristicIntentParser, LLMIntentParser
from .lastfm import LastFM
from .models import Candidate
from .recommender import Recommender
from .spotify import SpotifyAuth, SpotifyClient, TokenStore

app = typer.Typer(help="The Music: recommendations and prompt-to-playlist.", no_args_is_help=True)
console = Console()


def _spotify(s: Settings, cache: Cache) -> SpotifyClient:
    s.require("spotify_client_id")
    auth = SpotifyAuth(s.spotify_client_id, s.spotify_redirect_uri, TokenStore(s.token_path))
    return SpotifyClient(auth.access_token, cache)


def _catalog(s: Settings, cache: Cache) -> Deezer | LastFM:
    """Deezer (free, no key) unless a Last.fm key (requires Last.fm Pro) is configured."""
    return LastFM(s.lastfm_api_key, cache) if s.lastfm_api_key else Deezer(cache)


def _taste(s: Settings) -> TasteProfile:
    try:
        return TasteProfile.load(s.history_path)
    except RuntimeError:
        console.print("[yellow]No synced history; results won't be personalized. "
                      "Run `themusic sync`.[/yellow]")
        return TasteProfile()


@app.command()
def login() -> None:
    """Log in to Spotify (opens a browser)."""
    s = load_settings()
    s.require("spotify_client_id")
    auth = SpotifyAuth(s.spotify_client_id, s.spotify_redirect_uri, TokenStore(s.token_path))
    auth.login()
    me = SpotifyClient(auth.access_token).me()
    console.print(f"[green]Logged in as {me.get('display_name') or me['id']}[/green]")


@app.command()
def sync(
    export: list[Path] = typer.Option(  # noqa: B008
        None, "--export", "-e",
        help="Spotify extended streaming history JSON files (Streaming_History_Audio_*.json).",
    ),
) -> None:
    """Pull your top tracks/artists, recent plays and saved tracks into a taste profile."""
    s = load_settings()
    sp = _spotify(s, Cache(s.cache_path))
    ranges = ["short_term", "medium_term", "long_term"]
    with console.status("Fetching listening data from Spotify..."):
        top_tracks = {r: sp.top_tracks(r) for r in ranges}
        top_artists = {r: sp.top_artists(r) for r in ranges}
        recent = sp.recently_played()
        saved = sp.saved_tracks()
    profile = build_from_spotify(top_tracks, top_artists, recent, saved)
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
) -> None:
    """Build a playlist from a natural-language prompt."""
    s = load_settings()
    cache = Cache(s.cache_path)
    catalog = _catalog(s, cache)
    parser = (
        LLMIntentParser(s.llm_api_key, s.llm_base_url, s.llm_model)
        if s.llm_api_key and s.llm_model else HeuristicIntentParser(catalog.artist_exists)
    )
    with console.status("Understanding your prompt..."):
        intent = parser.parse(prompt)
    if length:
        intent.length = length
    console.print(f"[dim]Seeds: {intent.seed_artists or '-'} | moods: {intent.moods or '-'} | "
                  f"genres: {intent.genres or '-'} | energy: {intent.energy or '-'} | "
                  f"{intent.length} songs[/dim]")
    rec = Recommender(catalog, make_embedder(s.embedding_model), _taste(s))
    with console.status("Finding and ranking songs (first run is slower while caches fill)..."):
        tracks = rec.playlist(intent)
    _show(tracks, explain)
    if save:
        _save(s, cache, intent.title or prompt[:60], f"The Music: {prompt}", tracks, public)


@app.command()
def recommend(
    n: int = typer.Option(30, "--n", "-n"),
    save: bool = typer.Option(False, "--save"),
    explain: bool = typer.Option(False, "--explain"),
) -> None:
    """New songs picked from your listening history."""
    s = load_settings()
    cache = Cache(s.cache_path)
    taste_profile = TasteProfile.load(s.history_path)
    rec = Recommender(_catalog(s, cache), make_embedder(s.embedding_model), taste_profile)
    with console.status("Finding songs you'll like..."):
        tracks = rec.recommend(n)
    _show(tracks, explain)
    if save:
        _save(s, cache, "The Music: For You", "Picked from your listening history", tracks, False)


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
    with console.status("Matching songs on Spotify..."):
        for c in tracks:
            uri = c.track.spotify_uri or sp.find_track(c.track.name, c.track.artist)
            (uris.append(uri) if uri else missing.append(f"{c.track.name} - {c.track.artist}"))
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
    queries = seed_queries(_taste(s))
    collector = PlaylistCollector(Deezer(Cache(s.cache_path)), out, per_query=per_query)
    from rich.progress import Progress

    with Progress(console=console) as bar:
        task = bar.add_task("Collecting playlists", total=playlists)

        def progress(have: int, total: int, label: str) -> None:
            bar.update(task, completed=have, description=label[:40])

        new = collector.run(queries, max_playlists=playlists, progress=progress)
    console.print(f"[green]Collected {new} new playlists[/green] -> {out}")


if __name__ == "__main__":
    app()
