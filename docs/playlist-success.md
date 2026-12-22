# Playlist success benchmark v1

This measures how often an entire ten-song prompt mix clears a fixed quality
bar. It does not measure listener approval or the chance of beating another
model. Run the committed development snapshot from the repository root:

    python scripts/playlist_success.py docs/playlist-dev.json

## Protocol

Freeze prompt ids, wording, genre family, rubric and model revision before
collecting results. Use eight equally represented families (country, EDM,
K-pop, Latin, pop, rap, R&B, rock), with artist, song, activity, exclusion
and combined genre/mood requests. Development prompts cannot certify the
target. Keep the unseen confirmation suite separate, deduplicate against
training and development (including paraphrases), and retire it after use.
Never omit failed or missing requests.

- Use a cold-start heuristic web mix, hashing encoder, unpinned, ten new
  tracks. Use only [public metadata](https://api.deezer.com/). Check ten
  distinct track keys, no exact excluded artist or reference track, then
  replay the selector at 0/30/50/70/100% Discovery. The synthetic library
  includes keys whose first SHA-256 byte is below 128. All five lists must
  satisfy their exact quota, uniqueness and exclusion constraints.
- Show Claude Sonnet 4.6 just the prompt and ordered titles/artists, no model
  identity. Score request fit 0–70 (genre, neighborhood, reference sound,
  mood, energy, activity, exclusions), coherence and opening 0–20, appropriate
  variety 0–10. Require fit ≥56 and total ≥80. Explicit exclusion violations
  fail. No bonus for fame or title overlap. Reuse grades on identical inputs.
  Zero quality fields on incomplete lists are failure placeholders.
- Require ≥95% overall on at least 200 unseen requests, ≥90% in each family
  and no missing results, quota failures or exclusion violations. At 25 per
  family that means at least 23 per family and 190 overall. The CLI computes
  a Wilson interval; the threshold applies to the observed rate, not a
  confidence lower bound. The scorer cannot verify input provenance itself.

## Development round 1

These are the 72 earlier evaluation prompts, now development data only.
Different playlists were scored independently, not as head-to-head choices.

| Variant | Passed | Complete | Exact Discovery checks |
|---|---:|---:|---:|
| Balanced before activity fixes | 15/72 | 68/72 | 340/360 |
| Balanced with activity fixes | 18/72 | 72/72 | 360/360 |
| Experimental interaction adjustment | 20/72 | 72/72 | 360/360 |

The activity fix changed eight lists. The retrained adjustment used the prior
1,200 numeric grades to fit regularized interactions between chart, artist,
genre, popularity and mood evidence. It gained seven passes but lost five,
including regressions in EDM and K-pop. Keep Balanced. Pop passed zero of nine
in both later variants. Better genre and energy evidence is a priority.

One judge marked a solo recording by a group member as violating an exclusion
of the group. The flag is retained, not counted as a confirmed SQL or catalog
filter failure. Scores reflect a single judge's metadata-based estimates,
not audio, personalization, real votes or proof of generalization.

## Follow-up experiments

| Approach | Development | Additional diagnostic |
|---|---:|---:|
| Balanced | 18/72 | 6/40 |
| Joint genre and mood charts | 23/72 | 7/40 |
| Joint charts and inferred track profiles | 24/72 | 7/40 |
| Joint charts and offline playlist editor | 41/72 | 15/40 |

The editor (GPT-5.4-mini) chose indices from public catalog candidates for
synthetic prompts. Claude Sonnet 4.6 graded the resulting lists. On the
40 additional prompts it gained ten passes and lost one relative to Balanced.
These prompts were reused across experiments, not reserved for certification.
The editor is not part of the app. Joint charts are off by default: one
additional pass alone does not justify extra catalog requests.

Four diagnostic requests had insufficient candidates. Three used “angry”,
which could resolve to an artist or obscure the requested name. The fourth
resolved two artists to a single collaboration with one track. The mood
parser change follows these measurements; its regression tests check intent,
not end-to-end success. Keep these examples outside future certification sets.
