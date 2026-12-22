# Offline prompt checks

Run `themusic eval-prompts` from an installed checkout. It prints JSON to stdout.
Use `python -m pytest -q tests/test_prompt_eval.py tests/test_intent.py` for
regression checks. Unlike `themusic eval`, this command does not read playlists,
train models, write to the profile directory, or call Spotify, Deezer or an LLM.

The fixture exercises the real heuristic parser with an exact local artist lookup,
the hashing embedder and heuristic recommender. Each prompt gets one prepared pool.
As with the playlist controls, the harness overrides length (12) and Discovery
(0%, 25%, 50%, 75%, 100%) and calls `select(..., mix=True)` on that pool.
These are five settings on the same data, not five independent samples.

## What the numbers mean

The catalog has 14 artists with eight synthetic tracks each. The profile knows
every other track. Two intentionally off-genre neighbors have much higher listener
counts and ten times the history weight. Every artist has two party tracks and
six late-night driving tracks. The fixture labels are invented for this check,
not verified artist classifications or a real user's listening history.

- `genre_hits`: tracks in the expected genre family (house/electronic for Jigitz,
  melodic rap/R&B for Don Toliver and Drake). Uses original fixture labels, not
  chart tags added by the recommender.
- `neighborhood_hits`: tracks by named artists or explicitly accepted neighbors.
  These sets overlap the genre labels exactly in this fixture. Use `seed_hits`
  and `seeds_played` to distinguish direct artist representation from genre fit.
- `mood_hits`: tracks labeled for a night drive, or null for prompts without a mood.
- `target_met`: requires all 12 tracks and exactly 0, 3, 6, 9 or 12 new tracks
  respectively. New means absent from the synthetic profile by normalized track key.

## Before and after seed genre preference

Counts below are **per 12-track playlist**. Each row produced the same relevance
counts at all five settings. With the same parser and fixture, genre matches
increased from 185/240 to 240/240 slots. Both runs met 20/20 full-length
Discovery targets. Direct seed and mood counts did not change.

| Prompt | Genre before | Genre after | Direct seed tracks | Night drive hits |
| --- | ---: | ---: | ---: | ---: |
| jigitz vibes | 10 | 12 | 3 | n/a |
| familiar jigitz vibes, house/EDM but not rap | 11 | 12 | 3 | n/a |
| Don Toliver and Drake late night drive | 8 | 12 | 6 | 12 |
| new tracks like Don Toliver & Drake for a late-night drive | 8 | 12 | 6 | 12 |

All requested artists were parsed and played. Popular off-genre neighbors no
longer won slots in this fixture, which has ample in-genre supply. The parser
does not add a positive rap chart for “not rap”; this is not a hard genre ban.
This small deterministic stress test
does not measure live artist resolution, real listening satisfaction, or learned
model quality. Compare revisions on unchanged cases and check held-out ranking
separately before drawing conclusions about those models.
