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

## Catalog-verified curation experiment

Run `python scripts/playlist_success.py docs/playlist-curated-dev.json` to
recompute the metrics from anonymized numeric grades and synthetic prompts.
This is a replay of scoring, not a fresh model run. The 40 diagnostics were
used during iteration. None of these 112 prompts can certify the goal.

| Offline candidate | Development | Diagnostics |
|---|---:|---:|
| Verified proposals and catalog shortlist | 68/72 | 31/40 |
| Additional artist and energy review | 68/72 | 37/40 |
| Additional exercise-specific review | 70/72 | 37/40 |

The last candidate passed 107/112 and all 560 synthetic Discovery checks.
EDM was weakest at 12/14. The remaining misses involved energy, variety or
the stylistic fit of neighboring artists. Repeated grading of unchanged
lists was avoided. These results do not measure the shipped Balanced ranker.

GPT-5.4 proposed titles from synthetic requests. We retained up to 12
verified title/artist matches per request from public Deezer data, then
GPT-6 Luna chose from those and up to 115 eligible catalog candidates.
For one truncated selection we used its verified proposal order instead.
The artist review can relax the default artist cap on direct requests, not
song references. The exercise pass checks for sustained momentum. The
existing selector enforces uniqueness, exclusions and the library split.
Claude Sonnet 4.6 independently graded ordered titles and artists without
seeing the model, its reasoning or previous grades.

No online curation service is enabled. The app does not send personal
library data or guest requests to these experiment models. The optional
artist cap is off by default. Only a separate, frozen, unseen evaluation
can establish whether the offline candidate clears the target.

## Closed confirmation and local fallback

The offline candidate passed 124/200 unseen prompts (62%, Wilson interval
55.1–68.4%). Seven incomplete playlists and one missing result counted as
failures. Six requests used verified proposal order; seven kept the previous
stage's ordering during review, with three overlapping requests. This set
is retired. The online model pipeline was not enabled in Remi.

Balanced retains its fitted weights. For unpinned Create mixes that still
miss the Discovery target after normal retrieval, it can now try up to 40
additional cached chart tracks from up to ten already selected artists.
It accepts a retry only if it fills more requested slots without shortening
the list. No new network call or model service is needed for this lookup.

Offline diagnostic: replay 112 development catalog snapshots (joint and
refreshed pools) through Balanced at five Discovery settings with synthetic
membership, no further retrieval and a fixed public chart cache. Full pools
met 560/560 split checks both ways, with identical output. Artificially
limiting each pool to its first 12 candidates changed exact split checks
from 131/560 to 388/560. This stress test measures availability, not taste,
quality, or production success. A cold chart cache may offer no improvement.

## Request wording round, December 23, 2026

This round taught the bundled-song matcher more ways to phrase a request. It
compared the previous main (`31d8360`) with the change on two new sets of 200
prompts, 25 per family. One set was used for tuning. The other was scored once,
after the code was frozen. Claude Sonnet 4.6 graded every playlist twice with
the rubric above. Both columns show the two grading passes. The Discovery
replay was not run, so this is not a full certification run.

| Version | Tuning set | Unseen set |
|---|---:|---:|
| Previous main | 142 and 147 of 200 | 136 and 134 of 200 |
| This change | 162 and 161 of 200 | 142 and 139 of 200 |

On the unseen set the average rose from 67.5% to 70.25%. A paired bootstrap
puts the gain between 0.75 and 5.25 points. Only 17 of the 200 playlists
changed: seven improved, one slipped and nine kept the same result. Exclusion
violations stayed at seven per pass. The tuning gain was about 8.5 points, so
most of it was specific to the tuning prompts.

| Family, of 25 | Previous main | This change |
|---|---:|---:|
| Country | 16 | 17 |
| EDM | 18 | 18 |
| K-pop | 13.5 | 13.5 |
| Latin | 17 | 18 |
| Pop | 13.5 | 14.5 |
| Rap | 19.5 | 20 |
| R&B | 20.5 | 20.5 |
| Rock | 17 | 19 |

Artist requests are the weakest kind at 20 of 40, up from 17. The 95% target is
not met. The unseen set is now retired.

## With a language model

The optional model step was rewritten so the model names songs of its own, uses
the shortlist as a supplement and marks its weakest picks. It was tuned on the
tuning set above, then compared once on 200 new prompts, 25 per family, with
the code frozen. Claude Opus 5.5 chose the songs. Claude Sonnet 4.6 graded each
playlist once with the same rubric. The Discovery replay was not run.

| Version | Passed | Exclusion violations | Median time per mix |
|---|---:|---:|---:|
| Remi alone, no model | 137 of 200 (68.5%) | 3 | 0.2 s |
| Previous model step | 180 of 200 (90%) | 0 | 7.2 s |
| New model step | 184 of 200 (92%) | 0 | 13.4 s |

A model adds 23.5 points over Remi alone, with a paired bootstrap interval of
17.5 to 30. The new step gained 2 points over the previous one: eleven
playlists improved and seven slipped. Its interval runs from 2 points worse to
6.5 better, so that gain is not established. On the tuning set the gain was
larger, about 89% to 93.5%.

| Family, of 25 | Remi alone | Previous step | New step |
|---|---:|---:|---:|
| Country | 19 | 23 | 24 |
| EDM | 15 | 24 | 25 |
| K-pop | 13 | 15 | 18 |
| Latin | 19 | 24 | 22 |
| Pop | 17 | 24 | 23 |
| Rap | 19 | 23 | 24 |
| R&B | 19 | 23 | 25 |
| Rock | 16 | 24 | 23 |

The frozen version also had 295 more artist lists. They changed none of the 200
playlists Remi made alone, so they were left out. Whole-request expert lists
lowered the tuning set from 81% to 75% and were dropped.

The 95% target is not met, with or without a model. K-pop is the weakest family
in every version. These prompts are now retired.

## Artist requests without a model

Requests such as "Selena and other 90s Tejano artists" often got ten songs by
the named artist. They now share the mix about evenly. Requests such as "like
Orbital, big synthy electronic" could also drop the named artist and close
neighbors when their songs only loosely matched the genre word. Those songs now
qualify.

The change was made on retired prompts, frozen and compared once on 80 new
artist requests, ten per family. Remi ran without a model. Claude Sonnet 4.6
graded each playlist once with the rubric above.

| Version | Passed |
|---|---:|
| Previous main | 52 of 80 (65%) |
| This change | 58 of 80 (72.5%) |

Eighteen playlists changed: six went from failing to passing and none went the
other way. K-pop stayed weakest at 3 of 10. Other kinds of request were not
measured again, so there is no new overall score. Across the 800 retired
prompts only artist requests changed. These 80 prompts are now retired.

## K-pop requests without a model

Remi now plays a named starting song first, in every genre. It also recognizes
possessives such as "SEVENTEEN's softer side", phrases such as "fourth gen boy
groups", and group names typed in capitals. Pop requests that name only K-pop or
J-pop artists stay in that scene.

The change was made on retired prompts, frozen and compared once on 80 new
K-pop requests. Remi ran without a model. Claude Sonnet 4.6 graded each playlist
once with the rubric above.

| Kind, of 16 | Previous main | This change |
|---|---:|---:|
| Activity | 15 | 15 |
| Artist | 10 | 10 |
| Exclusion | 7 | 7 |
| Mood | 11 | 11 |
| Song | 11 | 14 |
| Total, of 80 | 54 (67.5%) | 57 (71.3%) |

Only five playlists changed. Three went from failing to passing, all because the
requested song now opens the playlist, and none went the other way. The gain is
small and the reading fixes did not add a pass here. Exclusions are the weakest
kind. Other genres were not measured again, so there is no new overall score.
These 80 prompts are now retired.

## Plain wording without a model

Remi now reads a few more ways people name things. "Orbital's Halcyon" and
"codeine crazy future" are a song and its artist. "In SOPHIE's lane" and "think
Burial" ask for music like that artist. "No Poison" in a glam metal request
leaves out the band. "Skipping obvious hits" asks for deeper cuts, and "no slow
songs" keeps slow songs out. A song named with its singer no longer fills the
playlist with that singer, and "vocal-heavy" is about singing, not a heavy mood.
"Bass-heavy drill" stays drill.

The work was done on 200 practice prompts, then compared on 200 new prompts
across all eight genres. Remi ran without a model. Claude Sonnet 4.6 was not
available for this round, so a smaller model graded each playlist twice with the
rubric above. It is much stricter than Sonnet 4.6, mostly on requests for music
like an artist or song, so these numbers show the difference between the two
versions only. They cannot be compared with the other tables in this document
or with the 95% target.

| Kind, of 40 | Previous main | This change |
|---|---:|---:|
| Activity | 24.5 | 25 |
| Artist | 18.5 | 20 |
| Exclusion | 14 | 14.5 |
| Mood | 30.5 | 30.5 |
| Song | 15 | 17.5 |
| Total, of 200 | 102.5 (51.2%) | 107.5 (53.8%) |

Twenty-nine playlists changed. Seven passed more often and one passed less
often, a grunge playlist that sat on the pass line in both versions. On the
practice prompts the same grader gave 120 of 200 before and 125.5 after. K-pop
is still the weakest genre and exclusions the weakest kind. These 200 prompts
are now retired.
