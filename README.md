# Remi Music

Remi is a personal music recommender and natural-language playlist generator for you and a few friends.

Upgrading from The Music? Reinstall the checkout with `python -m pip install -e .`
and run `remi`. Existing `THEMUSIC_HOME` and `THEMUSIC_ENGINE` settings still work.
New installations default to `~/.remi`. If that directory is absent, Remi uses
an existing `~/.themusic` instead. Set `REMI_HOME` explicitly to choose a library.

```bash
remi playlist "Don Toliver and Drake vibes, late night" --save
remi recommend --save
```

## How it works

Short version below; for a plain-language walkthrough with worked examples, see
[How recommendations work](#how-recommendations-work).

Remi ships with [song facts](docs/atlas.md): 111,000 songs with their genres, energy, mood, subjects and
years, and lists of what an expert would play. A mix comes from those, so it needs no Spotify request.
Live lookups fill in what they lack.

| Stage | What happens | ML involved |
|---|---|---|
| Understand the request | Artists, songs, genres, moods, situations, years, languages, voices, tempo, subjects, films, length, and what to leave out | Local word lists |
| Taste profile | Top tracks/artists, recent plays, saved tracks, and optionally your full streaming export become weighted artist/track scores | Frequency + exponential recency decay |
| Score | Every song gets points for each part of the request. Songs that break a condition are out | Weights fitted on rated songs, song similarity learned from expert lists, artist neighbors learned from public playlists |
| Pick | The best songs that also go with each other, within your Discovery setting | Similarity to the rest of the mix |
| Order | A strong opener, then small steps in energy | |
| Optional LLM | Names songs of its own, adds from a shortlist, and orders the result. Every title is checked | Any OpenAI-compatible model |
| Live lookups | For artists and styles without song facts: Deezer related artists and playlists, [ranked](#2-the-pipeline-retrieve-rank-sequence) and sequenced | Sentence embeddings, ALS and shared playlists |

Why not Spotify's recommendations? Spotify closed `/recommendations`, `/audio-features`,
`/audio-analysis` and related-artists to new apps in Nov 2024, so this project builds its own
signals from Deezer's free public API and your listening history. Only Personal-tier endpoints are used.

### What you can ask for

| Ask for | Example |
|---|---|
| A mood or situation | `quiet songs for a rainy sunday`, `angry gym music`, `cooking dinner for friends` |
| A sound and a time | `90s boom bap`, `upbeat 80s synthpop`, `bossa nova from the 60s` |
| Artists or songs as a direction | `like Frank Ocean but happier`, `songs similar to Redbone by Childish Gambino` |
| What to leave out | `workout rap, no Drake`, `piano without vocals`, `90s r&b, nothing explicit` |
| A subject | `songs about moving to a new city` |
| Voices, languages, tempo, length | `spanish songs by women`, `170 bpm for running`, `an hour of jazz` |
| Films, shows, games, instruments | `songs from Guardians of the Galaxy`, `rock with saxophone` |
| Several of these | `sad indie folk like Bon Iver, mostly deep cuts, 15 songs` |

The **Heard** row shows what was understood. Then use **Change this mix** to refine it in words:
`more upbeat`, `no Drake`, `add some 90s songs`. Songs that still fit stay.

### Compare mixes

In Create, enter a prompt and choose **Compare mixes**. Both methods rank the same
candidate pool with the same Discovery target, exclusions and feedback. The test
compares up to ten recommendations per side, excluding your selected starting
tracks. The current scorer competes with one that removes the popularity bonus,
reduces the artist bonus, rewards reference and mood matches, and softens repeats.

Mark songs you'd keep, then vote A, B or Tie to reveal the randomized assignment.
Shared songs count for both sides. Identical ordered lists only accept a tie.
Keep is an evaluation mark, not a library save or training signal. Each test gets
one vote. The scoreboard counts rated tests, including reruns, not unique listeners.

**Recent tests** lists the last 20 prompts. Rerun uses the original request with
today's catalog, taste and ranking code, not a frozen copy of the old candidate pool.
The local account's `evaluations.sqlite3` stores requests, ordered results, method
versions and votes separately from playlists. Baseline and challenger share one
retrieval pass; this tests ranking, not the quality of different catalogs.

### Roadmap

- **M1 (done):** data pipeline, baseline hybrid ranker, prompt to playlist CLI, saving to Spotify.
- **M2:** ALS and item2vec on collected playlists only, with offline tests for continuation and artist discovery.
- **M3:** learned ranker (LightGBM LambdaRank) using feedback (skips/saves), sequential model
  (SASRec-style) for "what you're into right now".
- **M4:** opt-in shared server for invited friends. See Shared mode and Hosting below.

## How recommendations work

This section explains, in plain language, how Remi turns your listening history and a prompt
like "Don Toliver and Drake vibes, late night" into a playlist. Small worked examples use made-up
numbers so the math is easy to follow. The deployed ALS model uses 256 numbers per song.

It covers the live lookups and the learned models. [Song facts](docs/atlas.md) explains how a request is
answered without them.

### 1. Where the data comes from

- **Spotify** provides your listening history (top tracks and artists, recent plays, saved songs, and
  optionally your full streaming export). That becomes your taste profile. Spotify is also where
  generated playlists get saved. Making a mix sends nothing to Spotify. Spotify sync files do
  not go into training, evaluation, or the ALS user vector. See [Spotify's API policy](https://developer.spotify.com/documentation/web-api/reference/search).
- **Deezer** provides additional track and artist metadata, popularity, related artists,
  album genres, and about 3,200 public playlists (`remi collect`) that the models learn from.
  Its API is free and needs no account. An exact artist name no longer needs a minimum fan count.
  If none of the requested artists have learned vectors, the app skips the learned similarity
  score instead of substituting your general listening preferences.

Why not Spotify for all of it? In Nov 2024 Spotify closed `/recommendations`, audio features and
related artists to new apps.

### 2. The pipeline: retrieve, rank, sequence

1. **Understand the prompt.** The prompt is turned into `{seed artists, moods, genres, energy, length,
   discovery}` with the local word lists. An LLM, if configured, reads what those don't cover.
   "Don Toliver and Drake vibes, late night" becomes seeds = Don Toliver, Drake; mood = late night;
   energy = low.
   In the web app, type `like "One Dance" by Drake but more mellow, with Don Toliver`
   to use a catalog-confirmed song as a reference without adding it. To keep the song,
   select it in Search, then add instructions under Mix direction. The Heard row shows
   recognized titles. On Macs with Swift and an English Natural Language sentence
   embedding, descriptions without explicit tags can match a small set of scenes
   locally. If unavailable or uncertain, Remi continues without that guess.
2. **Retrieve candidates** (a few hundred songs): top tracks of the seed artists and their Deezer
   related artists; songs from Deezer playlists matching the mood ("late night", plus "late night drake");
   artists from your taste; and, with a trained model, the nearest songs in the learned "vibe space"
   (source `emb`).
   For reference songs, Remi also checks song-themed Deezer playlists for the actual
   recording, favoring tracks nearby or repeated across playlists. This is not audio
   analysis. When song evidence is missing, artists and requested tags still apply.
3. **Rank.** Each candidate gets a score that is a weighted sum of features:

   | Feature | Meaning | Weight (no model / with model) |
   |---|---|---|
   | vibe | Text-embedding similarity between the prompt and the song's tags/genres | 1.0 / 0.6 |
   | seed | How close the artist is to your seed artists (Deezer related-artist rank) | 0.9 / 0.7 |
   | taste | How much you listen to this artist | 0.6 / 0.3 |
   | tag_hit | Share of the requested moods/genres the song is tagged with | 0.5 / 0.4 |
   | reference | Evidence from songs sharing a playlist, track tags or close learned vectors | 1.4 / 1.4 |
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
(`remi train`, `src/remi_music/als.py`).

**The grid.** Picture a big table with one row per playlist and one column per song (in the eval split,
2,867 playlists x 32,208 songs that appear in at least 2 playlists). A cell is 1 if the song is in the
playlist, otherwise 0.

**Vectors.** Every playlist and song has 256 numbers. Think of them as hidden sliders for musical
patterns, not literal measurements of mood or energy. Multiply corresponding numbers and add them
up to score a song against a playlist. Training pushes scores toward 1 for songs in it and 0 otherwise.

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
playlists, then solve all songs, for 10 rounds.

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
  21 times as much as an absent song in our NumPy trainer. Absence is weak evidence, not a dislike.
- **Regularization** \(\lambda = 0.05\), which keeps vectors from blowing up:

\[ x = \frac{\sum c \cdot y \cdot p}{\sum c \cdot y^2 + \lambda} \]

With 256 sliders the NumPy trainer solves a system of linear equations. To evaluate a partially
hidden playlist, it freezes the song vectors and solves once for the visible songs. This is called
fold-in. The live app does not fold your Spotify history into ALS.

**Shared playlists.** ALS squeezes every song into 256 numbers, which blurs songs that only appear in a few
playlists. So a second score counts directly how often a song shares a playlist with the ones you gave.
Short playlists count more than long ones, and songs that are everywhere count less. The learned score is
this count plus 0.6 times the ALS score. It beats either one alone (see [results](#offline-results)).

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
- **For independent, non-Spotify profiles only**, the taste score is partly debiased. The length
  is kept but softened: score \(= x \cdot y / |y|^{0.5}\). In the example, the gap shrinks from 10x to
  about 3x (\(0.48\) vs \(0.15\)).
- **The popularity weight is 0** when a trained model is loaded.
- **Discovery.** Asking for discovery ("new to me", "deep cuts") flips the familiarity bonus into a
  penalty.

### 6. How well it works (offline eval)

We hold out whole playlists, tune on validation playlists, and report on a separate test split.
For a 20-song playlist with all tracks known, show 10 and hide 10. Finding 3 hidden songs in
the first 10 guesses gives Recall@10 of 30%. NDCG rewards finding them earlier: positions
1, 2 and 3 beat positions 8, 9 and 10. Neither score predicts whether you will like a song.

The discovery test also removes every artist from the visible half from both guesses and
answers. This checks whether the system can do more than recommend another song by the
same artist. It does not measure whether the artist is new to you. See [results](#offline-results).

## M2: learned song embeddings

```bash
pip install -e ".[ml]"     # gensim + implicit for fast training (numpy fallbacks otherwise)
remi collect           # ~3,000 public Deezer playlists -> REMI_HOME/data/playlists.jsonl
remi train             # collected playlists only -> REMI_HOME/models/
remi eval              # offline eval of every engine -> tables + REMI_HOME/models/eval.json
remi playlist "late night drive vibes" --engine auto   # auto | heuristic | als | item2vec
```

Songs that share playlists get similar vectors. Two trainers produce one vector per song:
**implicit ALS** (Hu, Koren & Volinsky 2008) on the playlist x song matrix, and **item2vec**
(skip-gram with negative sampling, playlists as sentences). Each model also keeps artist vectors
(so unseen songs fall back to their artist) and learned *mood vectors*: the direction of playlists
titled "late night", "driving", and so on.

In the Recommender, a trained model adds:

- **Candidates** from the model's nearest neighbors of the request (source `emb`).
- An **`emb` feature** comparing songs to the requested artists and moods/genres: shared playlists
  blended with the model's vectors.
  With a model, `Weights.with_model()` sets `emb=1`, `pop=0`.
- Softer "outside your taste" penalties for songs the model can place.

`--engine auto` uses ALS (it wins the offline eval), then item2vec, then the M1 heuristic when
nothing is trained.

### Offline results

A fixed tenth of the playlists, chosen by a hash of their id, never went into training. Factors, rounds and
the blend were chosen on one half of it. The other half was scored once, at the end. No synced history was used.

| Test: 300 playlists | Recall@10 | NDCG@10 | Recall@50 | NDCG@50 |
|---|---:|---:|---:|---:|
| **Continuation** | | | | |
| Popularity | .004 | .012 | .016 | .014 |
| Artist affinity | .093 | .211 | .190 | .192 |
| ALS, 96 factors (the earlier model) | .076 | .202 | .230 | .213 |
| ALS, 256 factors | .095 | .243 | .286 | .263 |
| Shared playlists | .114 | .282 | .303 | .286 |
| Shared playlists and ALS | **.115** | **.285** | **.312** | **.294** |
| **Unseen artists** | | | | |
| Popularity | .003 | .006 | .014 | .010 |
| ALS, 96 factors (the earlier model) | .086 | .139 | .253 | .183 |
| ALS, 256 factors | .105 | .169 | .303 | .223 |
| Shared playlists | .111 | .188 | .296 | .226 |
| Shared playlists and ALS | **.124** | **.193** | **.311** | **.235** |

All models were trained on the same 8,236 public Deezer playlists with 116,699 songs. 248 of the 300 test
playlists had enough songs the models know, and 13,079 of their 28,514 songs were in the training vocabulary.
"Unseen artists" only counts songs by artists that aren't among the songs given.

These are ranking tests, not end-to-end prompt or listening tests. How well whole mixes fit a request is
measured in [playlist success](docs/playlist-success.md). The old personal five-fold experiment and
mixed-corpus results are not comparable to this benchmark.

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
3. **Optional LLM:** set `LLM_API_KEY`, `LLM_MODEL` (and `LLM_BASE_URL` for non-OpenAI providers) to let a
   language model choose and order the final songs, its own and ones from Remi's shortlist. It gets the
   request and public song titles, nothing about you. A small model may not improve on Remi alone, and a
   large one can take 15 seconds or more per mix (up to 41 in testing).
   `LLM_EDIT=off` keeps it to reading unusual requests.
4. Run:
   ```bash
   remi login
   remi sync              # full on first use, quick afterward
   remi sync --full       # optional: rebuild rankings and reconcile removed saves
   remi playlist "late night rnb, 20 songs" --explain
   ```

Full listening history: request **Extended streaming history** at
https://www.spotify.com/account/privacy/ (arrives by email in a few days) and pass the JSON files
to `remi sync --export`.

## Web UI

**Playlists** automatically keeps the last 50 unsaved Create mixes under Recent.
Opening or refreshing For You never adds to history. Use Save playlist or Save to Spotify
if you want to keep a particular For You mix.

For You remembers up to 300 recent song keys while the app is open. Refresh
aims to replace at least 80% of the songs when the catalog and pins allow it.
Pin favorites to keep them, or use **Undo refresh** to restore the previous
mix. A failed refresh leaves the current mix in place.

In a song’s menu, **Remove from mix** edits only that playlist. **Play less
like this** lowers the priority of that recording in future web mixes, not
the entire artist. Undo it immediately or restore it under **Your taste →
Play less often**. Preferences live in the local account-scoped
`preferences.sqlite3` store, not in Spotify.

New shared accounts can sync after signing in or choose up to five artists
for a first playlist. Artist selection uses Deezer and works during a Spotify
cooldown without requiring listening history or an LLM.

**Change this mix** edits an open mix in words: "more upbeat", "no SZA", "add some 90s songs". Pinned songs
and songs that still fit stay, and you can undo it.

Run `remi eval-prompts` for [offline prompt checks](docs/prompt-eval.md)
covering artist selection, genre fit, mood and Discovery. These synthetic
checks are separate from the held-out recommendation evaluation.

Mixes start from [song facts](docs/atlas.md). Set `REMI_ATLAS=off` to use live lookups only.
When songs are looked up, unpinned heuristic mixes use [Balanced](docs/ridge-study.md) by default.
It adjusts the [fitted baseline](docs/ranking-study.md) using weights trained
offline. Pinned mixes keep the baseline; item models and For You are unchanged.
Set `REMI_RANKER=fitted` to restore the previous default or `REMI_RANKER=classic`
to disable both adjustments before starting the server.

The [playlist success benchmark](docs/playlist-success.md) scores whole requests
against a fixed quality threshold, separately from pairwise preference.

Choose **Save playlist** to keep a mix indefinitely, or use the bookmark on a Recent
cover. Open a mix to rename it, reorder songs or remove tracks, then save your changes.
Moving a favorite back to Recent makes it eligible to expire. Only **Save to Spotify**
creates a Spotify playlist. Local mixes live in `~/.remi/playlists.sqlite3`
(or `REMI_HOME`) by Spotify account, with a separate collection for guests.

**Play on Spotify** sends the current order to your active Spotify Premium player
without creating a playlist. If you connected before playback support, go to
**Your taste → Reconnect Spotify** once to grant playback control. Start a song
on your phone or computer first if there is no active player.

**Refresh mix** keeps pinned songs in their slots. On Create mixes, set Discovery
before refreshing to change the target for the whole list, including pins. The app
prefers alternatives but can reuse songs if the pool is small. Undo restores the
previous draft, not a Spotify playlist. Save changes to keep the new order and pins.

**Save to Spotify** links a new Spotify playlist to the local mix. Later use
**Update in Spotify** to replace that playlist instead of creating another copy.
If Spotify's version changed or a song could not be matched, review the differences
before confirming. The app rechecks the version just before replacing tracks, but
Spotify does not support an atomic version check on replacement. Playlists exported
before linking was introduced are not retroactively paired.

**Your taste** defaults to Quick sync. With a verified profile, the browser starts a
quick sync on the next local calendar day while Remi is visible, or once on
return after an absence. The server uses its local midnight, not a rolling
24-hour window. A successful manual sync also counts for that day.
Tabs share a server-side guard. Cooldowns take priority; automatic checks never
initiate a full rebuild. Manual sync remains available between checks outside cooldowns.
Closing all tabs stops the timer. More than 50 plays between checks can leave gaps.
Automatic sync requires a cached account and never sends a readiness probe. After
connection, authorization or server failures it waits at least 15 minutes, or six
hours if the automatic request itself failed. Longer retry instructions take priority.
An automatic request that hits a rate limit stops immediately without retrying.

Quick sync checks the latest 50 plays and reads new saves
until it reaches a known save. With a cached account and one page of saves, that's two
Spotify requests. An older profile's first quick sync establishes a baseline from one
page of saves. Use Full sync to catch older changes, reconcile removals and refresh top
tracks and artists across all three time ranges. First use, an unverified account change
and CLI imports with `--export` trigger a full rebuild. Pass your export again when
rebuilding if you want to keep imported listening history.

For playlist matching, the app reuses unambiguous local Spotify IDs by exact title
and primary artist before searching Spotify. It remembers every search result, looks up several songs by
one artist at once, and turns down karaoke, covers and other wrong recordings. Before you save or play, it
says how many requests that will take. If Spotify's limit stops it, the next try picks up where it left off.
Opening a song in Spotify or copying the song list takes no request. The usage panel shows this installation's
Web API attempts by endpoint for the UTC day since tracking began, not remaining quota
or a reset time. The CLI and server share a local cooldown that survives restarts.

The profile merges matching artist/title pairs. The
optional account-local Spotify library browser counts distinct Spotify IDs instead, so the
totals can differ. A sync refreshes the profile, not the dated snapshot.

**Create** uses the discovery slider as a target for the fraction of new songs. On a synced
account, 0% and 100% are strict: the app returns fewer songs rather than filling from the
wrong group. In between, it rounds to the nearest song and fills shortages from the other
group. A song is familiar if it appears in the profile or the local library snapshot.
Saved songs count as familiar even without a recorded play. Missing history is not proof
that you have never listened to a track.

A local web app for the same pipeline: type a prompt, preview the results, see why each song
was picked, reorder or trim the list, and save it to Spotify. It also has a **For You** discovery
mix and a **Your taste** view of your synced history.

Needs Node 20+ for the frontend build.

```bash
npm --prefix frontend ci
npm --prefix frontend run build    # writes the bundle to src/remi_music/web/static/ (gitignored)
remi serve                     # http://127.0.0.1:8000; --no-open skips opening a browser
```

Previews are Deezer's 30-second clips, so playback works without logging in. Saving and syncing
need `remi login` or the **Connect Spotify** button in the app.

**Dev mode** (hot reload): keep `remi serve --no-open` running for the API, then run
`npm --prefix frontend run dev` and open http://127.0.0.1:5173. Vite proxies `/api` to port 8000.

### Shared mode for invited friends

The default server uses your local login and stays on loopback. **Never forward that server to
other people.** Start a separate instance with `--shared-origin` to require a Spotify sign-in
before showing anyone a Spotify-linked library. Friends do not need the repo, developer credentials,
or an API key.

On loopback, **Continue as guest** works even when Spotify sign-in is paused.
Search the Deezer catalog, create mixes and save them to a separate guest library.
Remi uses its built-in prompt parser, not the host's LLM key. Guests cannot sync,
use Spotify playback, export to Spotify or see a signed-in library. Hosted origins
do not offer guest access.

**Exit guest** returns to sign-in. Choose **Continue as guest** again in the same
browser profile to reopen the library, including after a restart. Anyone using
that browser profile can reopen it. Data lives under `REMI_HOME/guests/` on the
server. The browser cookie lasts one year from entry. Clearing cookies or closing
a private browsing session loses access, not the files. Guest mixes do not move
to your Spotify account when you sign in.

1. Build the frontend above. Set `SPOTIFY_CLIENT_ID` on the server. Keep the existing CLI
   redirect URI; shared mode derives its own from the origin.
2. In the [Spotify dashboard](https://developer.spotify.com/dashboard), add the exact redirect URI
   `http://127.0.0.1:8000/callback` for a local test. Under [User Management](https://developer.spotify.com/personal/documentation/web-api/concepts/user-management),
   add each friend's Spotify email. For shared hosting, also register the HTTPS origin plus
   `/callback`, e.g. `https://music.example.com/callback`.
3. Stop any server using port 8000. To test with two accounts on one machine, run:

   ```bash
   .venv/bin/remi serve --shared-origin http://127.0.0.1:8000
   ```

   Use two different browser profiles, not two tabs of one profile. Each person signs in,
   opens **Your Taste**, and runs their first full sync. Check the displayed Spotify name
   before saving. The account's first shared library starts empty, including for the owner.
   Nothing imports or replaces your local login, history, trained models, or playlists.
4. For friends on different devices, use one persistent server process behind a trusted
   HTTPS reverse proxy. Replace the example domain with your real host:

   ```bash
   .venv/bin/remi serve --no-open --shared-origin https://music.example.com
   ```

   Forward the entire origin, including `/callback`, to loopback port 8000. Preserve the
   original Host and Origin headers. Do not cache API responses or log callback query strings.
   Restrict access to the server, rate-limit login requests and protect the data directory
   and backups. The command does not provision hosting, DNS, or TLS.

**Storage and sessions.** Each verified Spotify ID gets its own directory under
`REMI_HOME/accounts/` (default `~/.remi/accounts/`), jobs, search index, and ranking
cache. The host administrator can access the files. A shared account without its own trained
model uses heuristic ranking. All accounts share the Spotify request budget and cooldown;
the daily sync schedule is per account. Sessions last up to seven days. Sign out on
shared devices. Signing out ends that browser session, not other devices or the saved library.
Spotify credentials and sessions are in memory only, so restarting signs everyone out.
Do not run multiple workers or replicas of `remi serve`; use the Vercel setup below for that. Playback controls target the signed-in user's
[active Premium device](https://developer.spotify.com/personal/documentation/web-api/reference/start-a-users-playback);
the in-app player is still for previews.

### Hosting on Vercel with Neon

The live copy is at [remi-music.vercel.app](https://remi-music.vercel.app). Pushing to `main` updates it.

`server.py` runs shared mode on Vercel with sign-ins, mixes, history and Spotify limits in
Postgres. Any number of server copies can share one database, and restarts keep people signed in.

1. Import the repo at [vercel.com/new](https://vercel.com/new). `vercel.json` sets the framework,
   region and time limit.
2. Under the project's **Storage** tab, add Neon. It sets `DATABASE_URL`. Tables are created on
   first use.
3. Set `SPOTIFY_CLIENT_ID` and keep Vercel's system environment variables enabled.
4. In the Spotify dashboard, add `https://<production domain>/callback` as a redirect URI and
   each friend under User Management.
5. Deploy. Only the production domain works; preview addresses return "Unexpected host".

The database stores a hash of each session cookie. Spotify credentials are encrypted with a key
derived from the cookie, so a copy of the database alone cannot use them. Libraries, mixes and
history are not encrypted by Remi. Local libraries are not copied; each account starts empty and
syncs after sign-in.

To run the Postgres tests, point `REMI_TEST_DATABASE_URL` at a disposable database. They delete
everything in its `public` schema.

### Web architecture

**How it fits together**

- `src/remi_music/web/app.py`: FastAPI routes. Slow work (playlist, For You, sync, save) runs as
  background jobs (`POST` returns a `job_id`; poll `GET /api/jobs/{id}` for progress and the
  result). Ranking, Spotify actions and sync have separate workers. Generation reads
  the last completed profile while a sync runs. In the same browser tab, an active sync
  survives navigation and reloads as long as the local server is still running.
- Create reuses up to 12 account-scoped candidate pools for five minutes and clears
  them after sync. Changing Discovery reranks locally unless more candidates are needed.
  The editor fetches missing art and preview metadata in small batches after ranking.
- `/api/preview/{deezer_id}` redirects to a freshly signed Deezer preview URL, because the
  signed URLs expire after a few hours.
- `/api/taste` is memoized per profile version and warmed when the server starts.
- `frontend/`: Vite + React + TypeScript. Interactive API docs are at `/api/docs`.

**Swapping the engine.** `src/remi_music/web/engine.py` is the only place the web app touches the
recommender. `Ranking.playlist` answers from the song facts (`match.py`, `mix.py`), then fills gaps with
`Ranking.look_up`, which uses the ranker described above. To try a different model (e.g. the Milestone 2 embeddings), change `ENGINE` and
`build_recommender` there. `contributions()` splits each score into the per-feature bars shown in
the "why" panel, so update it if the new engine's features differ.

## Development

With the Python dev dependencies and frontend packages installed, run
`make check` from the repository root for lint, tests, a type-checked frontend
build and a whitespace check. See [AGENTS.md](AGENTS.md) for project conventions.
The individual checks are:

```bash
pytest
ruff check .
npm --prefix frontend run build   # type-checks and builds the web UI
```

Tests run fully offline against fake Deezer and Spotify APIs.
