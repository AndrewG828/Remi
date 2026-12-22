# Remi Music: prompt ranking follow-up

Balanced is now the default for unpinned heuristic prompt mixes by project
choice: it had higher average scores on both tests but did not meet the
predeclared statistical threshold. Set `REMI_RANKER=fitted` and restart to return
to the [previous baseline](ranking-study.md), or use `classic` for neither adjustment. Modes have separate
comparison versions. The parser improvements apply in every mode.

## What changed

Treat activity descriptions such as “for a packed dance floor” as context,
retaining recognized tags instead of looking up “Packed” as an artist. Keep
explicit music cues and exclusions. Recognize work, school and class contexts
and quiet/bright mood descriptions. In a diagnostic replay of test 1, full
lists rose from 32/40 to 36/40 after the broader activity fix. Two results
were still empty and two short. Full lists are not proof of correct intent:
“with friends” can still introduce a spurious artist.

## Training and selection

The overnight fit lost variety and reduced the weight of song matches.
This fit prevents negative adjustments to reference and related-artist signals
and adds a 0.09 soft cost for repeated artists. It learns scoring adjustments,
not an LLM or a personal listening model. The same selector handles Discovery.

Run `.venv/bin/python scripts/replay_ridge.py` from the repository root to
reproduce the three weight vectors from [numeric training rows](ridge-train.csv).
60 prompts (36 prior training prompts plus 24 new ones), 20 shuffled tracks
each, 1,200 grades from Claude Sonnet 4.6 on a 0–4 scale. The model fits
within-prompt differences, with equal mass per genre family. No overnight
final-test grades were used. The 24 development prompts were reused from
overnight with fresh blinded comparisons. The selected model was frozen before
judging either test; no test grades were used to refit it.

| Development model | Wins | Losses | Other | Mean change / 100 |
|---|---:|---:|---:|---:|
| Conservative | 8 | 1 | 15 | +3.65 |
| Balanced | 10 | 2 | 12 | +4.00 |
| Responsive | 11 | 3 | 10 | +4.29 |

Balanced and Responsive tied on net wins. Balanced won the tie-break on
summed differences clipped to ±12 per request to limit outlier influence.

## Independent prompt sets

| Balanced vs fitted | Wins | Losses | Other | Mean change / 100 | One-sided sign p | Discovery, both |
|---|---:|---:|---:|---:|---:|---:|
| Test 1: schedule and mood fix | 13 | 7 | 20 | +1.03 | 0.132 | 160/200 |
| Test 2: broader activity parsing | 12 | 6 | 14 | +2.48 | 0.119 | 160/160 |

Each comparison used a shared pool from [Deezer](https://api.deezer.com/),
an empty profile, hashing encoder, ten discoveries and no pins. No Spotify
requests, listening histories or private votes. These are different prompt
sets with different retrieval logic: do not pool results or attribute the
score difference between tests to the parser. Test 2 used fresh wording,
not necessarily new artists or tracks. On test 2, distinct artists per list
rose from 7.25 to 7.59 and flagged seasonal titles fell from three to zero.

Claude Sonnet 4.6 evaluated anonymous title/artist lists twice in reverse
orders (70% fit, 20% coherence, 10% variety). A win requires agreement and
at least three points of mean difference. [Per-prompt results](ridge-eval.csv)
show both presentations, with +1 for Balanced, -1 for fitted and 0 otherwise.
Blank scores denote identical lists or shared empty results. Test 1 had ten
judged ties, six identical nonempty pairs and four empty pairs. Short lists
were retained, not replaced; the runner was adapted to record them. Test 2
had twelve judged ties and two identical pairs. This is one judge, not audio
analysis or evidence of listener satisfaction.

Promotion required sign p ≤ 0.05 excluding nondecisions, mean gain ≥ 2,
no family below -5, all five synthetic Discovery targets per prompt
(0/30/50/70/100%), exclusions, no seasonal increase, at most two additional
adjacent repeats and at most 0.5 fewer artists per list. Neither test passed
all gates. A separate integration test exposed loss of a reference neighbor
in a pinned starter mix. Pinned mixes therefore retain fitted scoring even
in experimental mode. The adjustment bypasses item models and does not
change For You.
