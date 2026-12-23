---
name: verify-remi
description: "Prove a Remi change works by running the tests, running the real app on natural-language prompts it has not seen, and reporting the mix pass rate against the 95% goal. Use after changing request reading, matching, ranking, the web app or the UI."
---

# Verify Remi

Run every command from the root of a checkout of `AndrewG828/Remi` unless a step says otherwise.

## 1. Check

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
npm --prefix frontend ci
make check
```

`make check` runs ruff, pytest (offline, fake Deezer and Spotify), the frontend type-check and build, and `git diff --check`. CI also checks the SQLite schema inside a built wheel (`.github/workflows/ci.yml`).

Offline regression checks on a synthetic catalog: `.venv/bin/remi eval-prompts`.

## 2. Run the real app

Always use a temporary `REMI_HOME`, so no saved Spotify login or personal data is touched. Never run `remi login`, `remi sync` or `--save` to verify.

```bash
export REMI_HOME=$(mktemp -d)
.venv/bin/remi playlist "shoegaze for a foggy morning commute, nothing by Slowdive, 10 songs"
.venv/bin/remi serve --no-open
```

The web app is at http://127.0.0.1:8000. For a UI change, drive the affected flow there in a browser: type a prompt in Create, read the **Heard** row, use **Change this mix**, and check the loading and failure states.

Mixes use the bundled song facts and, to fill gaps, Deezer's public API (network needed, no key). With `LLM_API_KEY` and `LLM_MODEL` set (environment or `.env`), a model also picks songs. Report which mode you ran; without the key the model step is unverified.

## 3. Pass rate on unseen prompts

Goal and rubric: `docs/playlist-success.md`. A claim about the goal needs at least 200 new prompts, 25 in each family (`rap edm rock country pop rnb kpop latin`), mixing artist, song, activity, exclusion and mood requests. A smaller set is a smoke test; say so.

Rules for held-out prompts:

- Write them after the code is frozen. None may repeat or paraphrase a prompt in `docs/playlist-*.json`, `docs/playlist-success.md`, `tests/` or earlier tuning.
- Never change code, word lists or resources in response to a held-out result and then re-score the same set. Tune on a separate set.
- A set is retired once scored. Count failed and missing requests as failures.

Write `/tmp/remi-verify/manifest.json` as `{"manifest": [{"id": "...", "family": "rap", "prompt": "..."}]}`. With `remi serve --no-open` running, generate every mix through the web API:

```bash
.venv/bin/python - <<'PY'
import json, time, httpx
root = "/tmp/remi-verify"
api = httpx.Client(base_url="http://127.0.0.1:8000", timeout=60)
mixes = {}
for row in json.load(open(f"{root}/manifest.json"))["manifest"]:
    job = api.post("/api/playlist", json={"prompt": row["prompt"], "length": 10}).json()["job_id"]
    while (state := api.get(f"/api/jobs/{job}").json())["status"] not in ("done", "error"):
        time.sleep(0.5)
    tracks = (state["result"] or {}).get("tracks", [])
    mixes[row["id"]] = {"prompt": row["prompt"], "error": state["error"],
                        "tracks": [f'{t["name"]} - {t["artist"]}' for t in tracks]}
    print(row["id"], len(tracks), state["error"] or "")
json.dump(mixes, open(f"{root}/mixes.json", "w"), indent=1)
PY
```

Grade each mix with a judge that sees only the prompt and the ordered titles and artists. This needs a model: the protocol uses Claude Sonnet 4.6, and the repo has no grading script. Name the judge you used; grades from a different judge are not comparable to the recorded runs.

Add one row per graded mix to a `results` array beside `manifest` in `/tmp/remi-verify/run.json`:

```json
{"id": "...", "unique": 10, "constraints": true, "violation": false, "targets": 5, "fit": 60, "coherence": 16, "variety": 8}
```

`targets` is the number of Discovery settings (0/30/50/70/100%) that passed the protocol's replay. The repo has no script for that replay. If you did not run it, `targets: 5` is only a placeholder: report the rate as "Discovery replay not run", never as certification.

```bash
python3 scripts/playlist_success.py /tmp/remi-verify/run.json
```

Report `success_rate`, `wilson_95`, `per_family`, `hard_failure_ids` and `goal_met` against the 95% goal, with prompt count, judge and LLM mode. `python3 scripts/playlist_success.py docs/playlist-dev.json` only replays old grades; it says nothing about the current code.

## Report

Say what ran, what it showed, and what was not run (browser flow, LLM step, grading, Spotify features).

## Keep both copies the same

This skill has two identical copies. When you change one, make the same change in the other:

- Claude Code: `.claude/skills/verify-remi/SKILL.md` in `AndrewG828/Remi`
- Perplexity: `verify-remi` at https://www.perplexity.ai/computer/skills
