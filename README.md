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
| Ranking | Score = vibe similarity + seed similarity + taste affinity + tag hits + popularity ± familiarity (+ learned-embedding similarity with a trained model) | Sentence embeddings of tag profiles vs. the prompt; ALS / item2vec song vectors (M2) |
| Sequencing | Per-artist caps, no back-to-back repeats, greedy ordering for smooth flow | Embedding similarity |

Why not Spotify's recommendations? Spotify closed `/recommendations`, `/audio-features`,
`/audio-analysis` and related-artists to new apps in Nov 2024, so this project builds its own
signals from Deezer's free public API and your listening history. (Last.fm is supported as an
optional source, but its API now requires a paid Pro subscription.) Only Personal-tier endpoints are used.

### Roadmap

- **M1 (done):** data pipeline, baseline hybrid ranker, prompt to playlist CLI, saving to Spotify.
- **M2 (this):** learned song embeddings from ~3,200 public Deezer playlists plus your history:
  implicit ALS (default engine) and item2vec, offline eval (recall@K / NDCG@K), and an `emb`
  ranking feature + embedding-neighbor candidates in the Recommender. See [M2](#m2-learned-song-embeddings).
- **M3:** learned ranker (LightGBM LambdaRank) using feedback (skips/saves), sequential model
  (SASRec-style) for "what you're into right now".
- **M4:** hosted web app for you and friends. (A local web UI already ships; see below.)

## M2: learned song embeddings

```bash
pip install -e ".[ml]"     # gensim + implicit for fast training (numpy fallbacks otherwise)
themusic collect           # ~3,000 public Deezer playlists -> THEMUSIC_HOME/data/playlists.jsonl
themusic train             # ALS + item2vec on playlists + your history -> THEMUSIC_HOME/models/
themusic eval              # offline eval of every engine -> tables + THEMUSIC_HOME/models/eval.json
themusic playlist "late night drive vibes" --engine auto   # auto | heuristic | als | item2vec
```

Songs that share playlists get similar vectors. Two trainers produce one vector per song:
**implicit ALS** (Hu, Koren & Volinsky 2008) on the playlist x song matrix, and **item2vec**
(skip-gram with negative sampling, playlists as sentences). Each model also keeps artist vectors
(so unseen songs fall back to their artist) and learned *mood vectors*: the direction of playlists
titled "late night", "driving", and so on.

In the Recommender, a trained model adds:

- **Candidates** from the model's nearest neighbors of the request (source `emb`).
- An **`emb` feature**: similarity to your taste (ALS fold-in of your history; multi-anchor
  similarity for item2vec), to the seed artists, and to the prompt's moods/genres, ranked within the
  candidate pool. With a model, `Weights.with_model()` sets `emb=1`, `pop=0`.
- Softer "outside your taste" penalties for songs the model can place.

`--engine auto` uses ALS (it wins the offline eval), then item2vec, then the M1 heuristic when
nothing is trained.

### Offline results

32,253 songs (in at least 2 playlists), 2,901 training playlists, 171 validation and 171 test
playlists (125 test playlists have 10+ in-vocabulary songs). The validation set tuned the
multi-anchor exponent and the hybrid weights (ALS fold-in + 0.1 x artist affinity + 0 x popularity).

Playlist continuation (see half of a held-out playlist, predict the other half):

| engine | R@10 | NDCG@10 | R@50 | NDCG@50 |
|---|---|---|---|---|
| popularity | .004 | .012 | .017 | .014 |
| M1 taste + popularity | .120 | .251 | .286 | .263 |
| ALS (fold-in) | .136 | .295 | .350 | .317 |
| ALS multi-anchor (cosine) | .091 | .197 | .257 | .225 |
| item2vec centroid | .064 | .136 | .189 | .162 |
| item2vec multi-anchor | .063 | .134 | .189 | .162 |
| **hybrid (tuned)** | **.141** | **.301** | **.370** | **.331** |

Your history (5 folds, each hiding a random 20% of 530 profile songs; models retrained per fold).
About 80 hidden songs per fold are in the vocabulary, so R@10 can't exceed ~0.12:

| engine | R@10 | NDCG@10 | R@50 | NDCG@50 |
|---|---|---|---|---|
| popularity | .002 | .016 | .020 | .028 |
| M1 taste + popularity | .007 | .079 | .038 | .065 |
| ALS (fold-in) | .032 | .247 | .090 | .167 |
| item2vec centroid | .040 | .411 | .061 | .174 |
| item2vec multi-anchor | .022 | .171 | .060 | .111 |
| hybrid (tuned) | .040 | .313 | .090 | .175 |

Excluding your top 10 artists (from both the hidden songs and the ranking), the task is much
harder: ALS / hybrid reach R@50 .077 vs .049 for M1 and .024 for popularity; the cosine engines are
near zero. Across folds NDCG@10 varies by roughly ±0.1, so treat the user-level rows as directional.

What we learned: multi-anchor scoring (a song scores high if it's close to *any* of your songs)
didn't beat the plain centroid on this data (the tuned exponent was p=1). ALS's raw dot product
wins because it keeps a popularity prior that cosine throws away; in the Recommender that prior is
partly removed again (`EmbConfig.norm_power=0.5`) so mood prompts don't collapse onto mega hits.
item2vec settings came from `scripts/exp_item2vec.py` (window 50, 30 epochs, sample 1e-4, 15
negatives, dim 128); the numpy SGNS backend gets within 0.01 NDCG of gensim.

### Before / after

"late night drive vibes", top 6 (with your taste profile):

- M1 heuristic: God's Plan, SICKO MODE, Hotline Bling, goosebumps, Excitement, MSG
- ALS engine: Sweater Weather, Sex Drugs Etc., Softcore, One Dance, Les, Passionfruit

"Don Toliver and Drake vibes, late night" stays in the neighborhood either way; with ALS it adds
deeper cuts (Hours In Silence, Doing It Wrong, Too Many Nights) in place of Finesse and 9.

## Setup

1. Python 3.11+.
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev,ml]"   # drop ",ml" for a numpy-only install (keyword matching, numpy trainers)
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

## Web UI

A local web app for the same pipeline: type a prompt, preview the results, see why each song
was picked, reorder or trim the list, and save it to Spotify. It also has a **For You** discovery
mix and a **Your taste** view of your synced history.

Needs Node 20+ for the frontend build.

```bash
npm --prefix frontend ci
npm --prefix frontend run build    # writes the bundle to src/themusic/web/static/ (gitignored)
themusic serve                     # http://127.0.0.1:8000; --no-open skips opening a browser
```

Previews are Deezer's 30-second clips, so playback works without logging in. Saving and syncing
need `themusic login` or the **Connect Spotify** button in the app.

**Dev mode** (hot reload): keep `themusic serve --no-open` running for the API, then run
`npm --prefix frontend run dev` and open http://127.0.0.1:5173. Vite proxies `/api` to port 8000.

**How it fits together**

- `src/themusic/web/app.py`: FastAPI routes. Slow work (playlist, For You, sync, save) runs as
  background jobs (`POST` returns a `job_id`; poll `GET /api/jobs/{id}` for progress and the
  result). Jobs run one at a time on a single worker thread.
- `/api/preview/{deezer_id}` redirects to a freshly signed Deezer preview URL, because the
  signed URLs expire after a few hours.
- `/api/taste` is memoized per profile version and warmed when the server starts.
- `frontend/`: Vite + React + TypeScript. Interactive API docs are at `/api/docs`.

**Swapping the engine.** `src/themusic/web/engine.py` is the only place the web app touches the
recommender. To try a different model (e.g. the Milestone 2 embeddings), change `ENGINE` and
`build_recommender` there. `contributions()` splits each score into the per-feature bars shown in
the "why" panel, so update it if the new engine's features differ.

## Development

```bash
pytest
ruff check .
npm --prefix frontend run build   # type-checks and builds the web UI
```

Tests run fully offline against fake Deezer, Last.fm and Spotify APIs.
