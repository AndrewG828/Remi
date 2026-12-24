# Working on Remi

Read the current diff and preserve unrelated edits. Use the existing checkout.
Keep personal data, tokens, model files and generated frontend assets out of Git.

## Boundaries

- Keep FastAPI handlers thin. Sync routes live in `web/sync_routes.py`, profile merging
  in `sync.py`, and request limits in `spotify/usage.py` under `src/remi_music/`.
- Use the shared Spotify client. Do not probe the live service to run tests. Test
  cooldowns with fake clocks, mocked HTTP and a temporary database. Check request
  counts, account isolation, restart behavior and duplicate syncs.
- Keep per-request ranking settings local. Check familiar/new extremes and prompt
  relevance when changing ranking. Compare quality on the same held-out split,
  not on a handpicked playlist or the training data.
- Bind SQL values. Test new and existing databases when changing persistence.
  Adding a column to CREATE TABLE does not upgrade an existing table.
- Every push to `main` deploys remi-music.vercel.app, so work on a branch.
- Point `REMI_TEST_DATABASE_URL` only at a disposable database: the Postgres tests
  delete everything in its `public` schema. Without it those tests are skipped.

## Comments

Do not write code comments unless absolutely necessary, such as a hazard the code cannot
express. Never use a comment to justify or excuse weak work. Fix the code instead.

## Verification

Run focused tests during development, then `make check` from the root before
shipping. Use `make backend` or `make frontend` for a single layer. For UI changes,
verify the affected flow, including loading and failure states. For schema or
package changes, inspect the built wheel for required resources.

## Project docs

`docs/PRODUCT.md` says what Remi does, `docs/DESIGN.md` how it is built.
