# Remi Music: blind ranking evaluation

The original ranker beat Song & mood overall. A fitted version of the original
earned a narrower rollout: use it for genre-plus-mood requests such as
“chill reggaeton” or “country for a party,” without a named artist or song.
Keep original scoring for artist and song prompts, including Drake and Jigitz.

## What changed

The previous Song & mood challenger could prefer a chill playlist with no
K-pop over K-pop tracks that only partly fit the mood. In the fitted version,
a track from a requested genre chart earns an additional 1.25 points, its
normalized popularity adds up to 0.25 extra points, and additional songs by
the same artist lose 0.30 points. These are bonuses, not hard genre bans.

In the web app, Create, refresh and the Current side of Compare use the same
decision. It does not change For You, ALS or item2vec. Set
`REMI_RANKER=classic` and restart to revert the scoring. Comparison votes
remain stored under their original experiment version; the new scoreboard
does not pool votes across versions.

## Blind results

Each row compares the first option to the second. Differences are average
judge points out of 100, not listener approval rates.

| Test | Comparison | Wins | Losses | Ties | Mean difference |
| --- | --- | ---: | ---: | ---: | ---: |
| Mixed prompts | Original vs Song & mood | 15 | 2 | 13 | +10.90 |
| Mixed prompts | Fitted vs original | 9 | 6 | 15 | +2.67 |
| Mixed prompts | Fitted vs Song & mood | 16 | 4 | 10 | +13.57 |
| Genre + mood | Fitted vs original | 21 | 5 | 4 | +24.15 |
| Genre + mood | Fitted vs Song & mood | 25 | 3 | 2 | +42.55 |

The original and Song & mood shared 164 of 300 song slots on the mixed test,
ignoring order. The judge preferred Song & mood for the mellow One Dance
request but reversed its preference for Jigitz when display order changed.
That reversal counts as a tie.

The narrower test was designed after early mixed results suggested genre
drift. It used 30 additional prompts, not a favorable slice of the first test.
The weights were frozen before either test. Genre-level results on this second
set show why the average is not a promise for every request:

| Family | Fitted wins / losses / ties vs original | Mean difference |
| --- | ---: | ---: |
| Hip-hop and rap | 1 / 1 / 3 | +0.1 |
| EDM | 3 / 2 / 0 | +16.7 |
| Country | 5 / 0 / 0 | +44.8 |
| K-pop | 3 / 1 / 1 | +4.1 |
| Latin | 5 / 0 / 0 | +54.1 |
| Rock and indie | 4 / 1 / 0 | +25.1 |

## How the decision was made

- **Inputs:** 90 authored prompts across six families, five per family in
  each split. Public title, artist and playlist metadata came from
  [Deezer](https://api.deezer.com/). No Spotify calls, private history, votes
  or account data were used. Each prompt had one shared candidate pool, an
  empty profile, the hashing text encoder, 100% Discovery and ten picks per arm.
  Training used the original retrieval code at a626dce; both tests used the
  revised parser, title filtering and strict artist scope for all arms.
- **Training:** Claude Sonnet 4.6 graded 596 shuffled prompt-song pairs
  from 0 to 4 for fit. The initial 32 recipes were extended with a genre
  bonus after inspecting training errors; newly introduced tracks received
  supplemental grades. Across 64 recipes, maximize equally weighted genre
  means of discounted relevance, penalizing each changed weight by 0.001.
  Recipe 42 scored 0.6782 before penalty, versus 0.6134 original and 0.5503
  Song & mood. These are training scores, not test results.
- **Testing:** The same judge graded anonymized playlists twice, in shuffled
  and reversed display order. The rubric was 70% request fit, 20% coherence
  including the opening tracks, and 10% variety. One prompt counts once.
  Both orders must agree with a mean gap of at least three points to call
  a win. Equal scores, reversals, and smaller differences count as ties.
- **Rollout:** Require all 30 prompts, a mean gain of at least two points over
  original, a positive gap over Song & mood and a one-sided sign-test tail
  of at most 0.05 excluding ties. The broad rollout failed (0.3036).
  The follow-up required at most 0.025 and no family losing more than five
  points on average. It passed (0.0012). These are screening rules, not
  population-level significance claims: charts overlap across prompts,
  there is one judge and only five prompts per family per split.
- **Limits:** The judge saw names and titles, not audio. Mood mismatches,
  seasonal tracks, and mislabeled genre playlists still occur. This measures
  ranking for a cold start, not personal taste or playback satisfaction.
  No LLM is called at serving time by this change.

## Replay the fit and decision

Run `python scripts/fit_prompt_ranker.py docs/ranking-grades.json` from the
repository root. The data contains prompts, anonymous song indices local to
each training row, grades and scores in both display orders, not catalog
downloads. The script reproduces weight selection and rollout decisions
without model access. It does not regenerate playlists or re-query the judge.
