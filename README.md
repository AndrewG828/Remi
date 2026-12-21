# The Music

Personal music recommender and natural-language playlist generator for you and a few friends.

```bash
themusic playlist "Don Toliver and Drake vibes, late night" --save
themusic recommend --save
```

## How it works

Short version below; for a plain-language walkthrough with worked examples, see
[How recommendations work](#how-recommendations-work).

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

## How recommendations work

This section explains, in plain language, how The Music turns your listening history and a prompt
like "Don Toliver and Drake vibes, late night" into a playlist. Small worked examples use made-up
numbers so the math is easy to follow. Real models use 64 numbers per song instead of 1.

### 1. Where the data comes from

- **Spotify** provides your listening history (top tracks and artists, recent plays, saved songs, and
  optionally your full streaming export). That becomes your taste profile. Spotify is also where
  generated playlists get saved. For artist prompts, the default parser checks your synced
  artists first, then searches Spotify for tracks with an exact primary artist match when
  signed in. Those tracks join the candidate pool, not necessarily the final playlist.
- **Deezer** provides additional track and artist metadata, popularity, related artists,
  album genres, and about 3,200 public playlists (`themusic collect`) that the models learn from.
  Its API is free and needs no account. An exact artist name no longer needs a minimum fan count.
  If none of the requested artists have learned vectors, the app skips the learned similarity
  score instead of substituting your general listening preferences.

Why not Spotify for all of it? In Nov 2024 Spotify closed `/recommendations`, audio features and
related artists to new apps. Last.fm API keys now need a paid Pro plan, so Last.fm is optional only.

### 2. The pipeline: retrieve, rank, sequence

1. **Understand the prompt.** The prompt is turned into `{seed artists, moods, genres, energy, length,
   discovery}`, using an LLM if one is configured, otherwise keywords plus artist lookup.
   "Don Toliver and Drake vibes, late night" becomes seeds = Don Toliver, Drake; mood = late night;
   energy = low.
2. **Retrieve candidates** (a few hundred songs): top tracks of the seed artists and their Deezer
   related artists; songs from Deezer playlists matching the mood ("late night", plus "late night drake");
   artists from your taste; and, with a trained model, the nearest songs in the learned "vibe space"
   (source `emb`).
3. **Rank.** Each candidate gets a score that is a weighted sum of features:

   | Feature | Meaning | Weight (no model / with model) |
   |---|---|---|
   | vibe | Text-embedding similarity between the prompt and the song's tags/genres | 1.0 / 0.6 |
   | seed | How close the artist is to your seed artists (Deezer related-artist rank) | 0.9 / 0.7 |
   | taste | How much you listen to this artist | 0.6 / 0.3 |
   | tag_hit | Share of the requested moods/genres the song is tagged with | 0.5 / 0.4 |
   | pop | Popularity (log listeners) | 0.15 / 0 |
   | familiarity | Songs you already know: a bonus by default, a penalty when you ask for discovery | 0.4 |
   | emb | Learned similarity to your seeds, mood and taste from the trained model (sections 3 to 5) | 0 / 1.0 |

   Two gates keep playlists on vibe:
   - **Seeded prompts:** a song whose artist is outside the seed artists' neighborhood loses the full
     seed weight, so an Ed Sheeran "late night" hit can't beat a Drake deep cut.
   - **Mood-only prompts** ("late night vibes"): the same applies to artists outside your taste, so it
     sounds like your late night, not the most popular one.

   With a trained model, these penalties are partly refunded when the embedding says the song is close
   anyway. Untagged songs lose 0.3 on mood prompts.
4. **Sequence.** Each artist is capped at `max(2, length / 10)` songs (one extra for seed artists),
   and duplicate titles are dropped. The order is then a greedy walk: each next song is 60% "sounds like
   the previous song" and 40% "high score", and back-to-back songs by the same artist are avoided.

The web app's "why" panel shows exactly these per-feature contributions for every song.

### 3. ALS: learning a vibe space from playlists

ALS (Alternating Least Squares for implicit feedback, Hu, Koren & Volinsky 2008) is the default model
(`themusic train`, `src/themusic/als.py`).

**The grid.** Picture a big table with one row per playlist and one column per song (in the eval split,
2,878 playlists x 32,253 songs that appear in at least 2 playlists). A cell is 1 if the song is in the
playlist, otherwise 0.

**Vectors.** Every song gets a list of 64 numbers \(y\), and every playlist (or user) gets 64 numbers
\(x\). These are positions in a "vibe space". You can think of them as hidden sliders like energy or
mood, though the learned sliders don't have human names. The predicted score is the dot product
\(x \cdot y\) (multiply slider by slider and add up). Training adjusts the vectors so the score is
near 1 for songs in a playlist and near 0 for songs that aren't.

**Least squares.** Pick the values whose squared misses add up to the smallest total. Example: three
friends rate a song 4, 6 and 8.

| Guess | Squared misses | Total |
|---|---|---|
| 5 | 1 + 1 + 9 | 11 |
| 6 | 4 + 0 + 4 | **8** |
| 7 | 9 + 1 + 1 | 11 |

The best guess is the average, 6.

**Alternating.** Solving for songs and playlists at the same time is hard. But if you freeze the song
vectors, the best playlist vectors have an exact formula, and vice versa. So ALS alternates: solve all
playlists, then solve all songs, for 15 rounds.

**The one-slider formula.** With one slider, the best playlist value is

\[ x = \frac{\sum y \cdot p}{\sum y^2} \]

where \(p\) is 1 if the song is in the playlist and 0 if not.
- The top is the **pull**: the sum of the song values for songs in the playlist (\(p = 0\) drops the
  rest).
- The bottom is the **brakes**: a sum over all songs, so \(x\) can't grow so big that every song
  scores high.

Worked example, one playlist:

| Song | y | In playlist (p) |
|---|---|---|
| After Party | 2 | 1 |
| SICKO MODE | 1.5 | 1 |
| keshi - blue | -1 | 0 |

\(x = (2 + 1.5) / (4 + 2.25 + 1) = 3.5 / 7.25 \approx 0.48\). Predictions: After Party 0.97,
SICKO MODE 0.72, blue -0.48. The two songs in the playlist score high, and the one that isn't
scores low.

The flip side (the song step): a new song is in the Hype playlist (x = 0.5) and the Party playlist
(x = 0.8), but not Sad (x = -0.6). Then \(y = (0.5 + 0.8) / (0.25 + 0.64 + 0.36) = 1.3 / 1.25 = 1.04\).
For the playlist above, the score is \(0.48 \times 1.04 = 0.50\), so the song is recommended.

**The real version** adds two things:
- A **confidence weight** \(c = 1 + \alpha w\) with \(\alpha = 20\). A song that is in a playlist counts
  21 times as much as one that isn't, so "not in this playlist" is only a weak no. For your own history,
  \(w\) is your listening weight (plays, rank, recency) scaled so your top song has \(w = 1\), so songs
  you play more count more.
- **Regularization** \(\lambda = 0.05\), which keeps vectors from blowing up:

\[ x = \frac{\sum c \cdot y \cdot p}{\sum c \cdot y^2 + \lambda} \]

With 64 sliders this is written with matrices, \(x = (Y^\top C Y + \lambda I)^{-1} Y^\top C p\), and
each step is still one exact solve. (The `implicit` library does this fast; a numpy version is the
fallback.)

**You in the vibe space.** Your listening history is "folded in" as one more playlist. That's one
solve with the song vectors frozen, which gives your own vector \(x\) without retraining. Songs are then
scored by \(x \cdot y\) (with the popularity correction in section 5).

item2vec (word2vec where playlists are sentences and songs are words) is a second engine
(`--engine item2vec`), but ALS beats it on playlist continuation (see below), so ALS is the default.

### 4. Dot products, in one picture

\[ a \cdot b = |a|\,|b|\cos\theta \]

- Same direction gives a large positive score (similar).
- Perpendicular gives 0 (unrelated: neutral, not a dislike).
- Opposite gives a negative score (opposite vibe).

The dot product is used because the model is trained with it (so it's the score the model actually
learned), because it rewards agreement and penalizes disagreement slider by slider, and because it keeps
each ALS step an exact least-squares solve. **Cosine similarity** is the same thing with lengths
removed: direction only.

### 5. Popularity bias, and what the code does about it

In the song step, \(y = \sum x \cdot p / \sum x^2\), the bottom is the same for every song. So a song
that appears in more playlists gets a longer vector. Example: SICKO MODE is in 20 hype playlists
(x = 0.5 each), and an underground song with the same vibe is in 2. If the bottom is 10, SICKO MODE gets
\(y = 10/10 = 1.0\), and the underground song gets \(y = 1/10 = 0.1\). Same direction, but 10x the
score. That's why mega hits (God's Plan, SICKO MODE, Hotline Bling) used to top prompts like "late night
drive vibes".

What the code does:
- **Similarity uses direction only.** Seed-artist, mood and item2vec scores use cosine on normalized
  vectors, after removing the average direction that every hit shares.
- **Mood vectors are centered.** A mood like "late night" is the average direction of playlists named or
  searched with it, minus half of the average of all playlists, so hits that are in every playlist
  don't own every mood.
- **The taste score is partly debiased.** Raw \(x \cdot y\) predicted held-out songs best, so the length
  is kept but softened: score \(= x \cdot y / |y|^{0.5}\). In the example, the gap shrinks from 10x to
  about 3x (\(0.48\) vs \(0.15\)).
- **The popularity weight is 0** when a trained model is loaded.
- **Discovery.** Asking for discovery ("new to me", "deep cuts") flips the familiarity bonus into a
  penalty.

Result on "late night drive vibes" with your history: God's Plan, SICKO MODE, Hotline Bling and
goosebumps dropped out of the top 25. They were replaced by songs like Sweater Weather, Passionfruit,
Too Many Nights and SLOW DANCING IN THE DARK.

### 6. How well it works (offline eval)

`themusic eval` hides part of each test playlist (171 held-out playlists) and checks whether each engine
ranks the hidden songs near the top. NDCG@10 is 1.0 if every top-10 slot is a hidden song, in the best
order, and 0 if none are.

| Engine | Recall@10 | NDCG@10 | Recall@50 | NDCG@50 |
|---|---|---|---|---|
| Popularity only | .004 | .012 | .017 | .014 |
| M1 heuristic (taste + popularity) | .120 | .251 | .286 | .263 |
| ALS (fold-in, dot product) | .136 | .295 | .350 | .317 |
| ALS (cosine) | .091 | .197 | .257 | .225 |
| item2vec | .064 | .136 | .189 | .162 |
| **Hybrid** (ALS + artist affinity, closest to the app) | **.141** | **.301** | **.370** | **.331** |

On your own history (5 folds, 20% of your songs hidden each time), ALS and the hybrid also beat M1
(NDCG@10 about .25 to .31 vs .08). The folds vary a lot, so treat that as directional. When your top 10
artists are excluded (true discovery), every engine scores low, but ALS is still about 2x M1.

The app also applies the popularity softening from section 5, which trades a little of this
held-out accuracy for fewer mega hits.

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
