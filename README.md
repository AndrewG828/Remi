# The Music

Personal music recommender and natural-language playlist generator for you and a few friends.

```bash
themusic playlist "Don Toliver and Drake vibes, late night" --save
themusic recommend --save
```

## How it works

Retrieve, rank, sequence: the same overall shape as production recommenders.

| Stage | What happens | ML involved |
|---|---|---|
| Understand prompt | Prompt becomes `{seed_artists, moods, genres, energy, length, discovery}` | LLM structured output (optional), with a keyword + artist-lookup fallback |
| Taste profile | Top tracks/artists, recent plays, saved tracks, and optionally your full streaming export become weighted artist/track scores | Frequency + exponential recency decay |
| Candidates | Seed artists + Deezer related artists, mood playlists ("late night vibes"), your taste neighborhood | Collaborative signals: related artists and playlist co-occurrence |
| Ranking | Score = vibe similarity + seed similarity + taste affinity + tag hits + popularity ± familiarity | Sentence embeddings of tag profiles vs. the prompt |
| Sequencing | Per-artist caps, no back-to-back repeats, greedy ordering for smooth flow | Embedding similarity |

Why not Spotify's recommendations? Spotify closed `/recommendations`, `/audio-features`,
`/audio-analysis` and related-artists to new apps in Nov 2024, so this project builds its own
signals from Deezer's free public API and your listening history. (Last.fm is supported as an
optional source, but its API now requires a paid Pro subscription.) Only Personal-tier endpoints are used.

### Roadmap

- **M1 (this):** data pipeline, baseline hybrid ranker, prompt to playlist CLI, saving to Spotify.
- **M2:** song embeddings (item2vec on public playlist/listening data such as ListenBrainz) plus an
  implicit-ALS baseline; offline eval (recall@K / NDCG@K on held-out recent plays).
- **M3:** learned ranker (LightGBM LambdaRank) using feedback (skips/saves), sequential model
  (SASRec-style) for "what you're into right now".
- **M4:** small web app (FastAPI + Next.js) for you and friends.

## Setup

1. Python 3.11+.
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev,ml]"   # drop ",ml" to skip PyTorch (falls back to keyword matching)
   cp .env.example .env
   ```
2. **Spotify app:** at https://developer.spotify.com/dashboard, create an app (Web API).
   - Redirect URI: `http://127.0.0.1:8888/callback` (Spotify rejects `localhost`).
   - Copy the Client ID into `SPOTIFY_CLIENT_ID`. No client secret needed (PKCE).
   - Under **User Management**, add the Spotify email of each friend (max 5 users on the Personal tier).
3. **Optional LLM:** set `LLM_API_KEY`, `LLM_MODEL` (and `LLM_BASE_URL` for non-OpenAI providers)
   for better prompt parsing.
4. Run:
   ```bash
   themusic login
   themusic sync              # add --export path/to/Streaming_History_Audio_*.json for full history
   themusic playlist "late night rnb, 20 songs" --explain
   ```

Full listening history: request **Extended streaming history** at
https://www.spotify.com/account/privacy/ (arrives by email in a few days) and pass the JSON files
to `themusic sync --export`.

## Development

```bash
pytest
ruff check .
```

Tests run fully offline against fake Deezer, Last.fm and Spotify APIs.
