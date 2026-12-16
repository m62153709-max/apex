# FROZEN nfl-v2.0-production

- spec_id: nfl-v2.0-production
- model_version: nfl-v2.0 (hash only; spec unchanged)
- frozen_at_utc: 2026-12-16T05:11:21.423670+00:00
- **spec hash (sha256 of sorted path:sha256 listing): `495102f378e41e7e0e80ee61d3f87e05fb991c5ef130412ca64d8bea628c9a22`**
- manifest lines hashed: 120 (data/manifests/nfl.jsonl, training-source entries, listing in frozen/prod/manifest_lines.jsonl)
- description: Production nfl-v2.0: game p_home = logit_full (NFL-E02), margin and total = ridge (NFL-E05/E06), players = Phase II primaries (NFL-E12..E20), as wired in labs/football/prospective.py. Identified from the plugin imports; files that exist only in the legacy forecast.py path are listed as well.
- missing (not hashed): []

## File hashes

- `labs/football/config.json` 43aefc0bf12f2fa603b39e4e3d4a4906c5950f326448d7d69104e13fa76fa030
- `labs/football/discrete_margin.json` 812b9ac503967e577acbd0bd933bd21698fb4e1f8a2a8445c213099d67141ed6
- `labs/football/features.py` 6f507b77529a80bf5e8f1dc5ddd05ce773e3988c929c0f1e43db37021428bb16
- `labs/football/forecast.py` 1517115013292b6a456a9cda3121fea991e23979fe241a8421d2b779d8eeb498
- `labs/football/games.py` 81c51c1004a38736cbc0c95ff172a9a76675369c224ba65d2562f8a9a50beeb5
- `labs/football/phase2/common.py` bc0e5f62e42323cc374e5a92ec114eb09668df32001edfddcb474a11d5874cff
- `labs/football/phase2/forecast_players.py` b5b4ff03f11fc4ddb41ad4390dc1f5f9d7905254f465b3b698e1d67e3f4febfa
- `labs/football/phase2/games.py` 2a69cfd7485325ddd424c9224971f3b26228c521d896ebc32e3c31c633985be0
- `labs/football/phase2/games_config.json` b575085035851abf87f66b0a91723c8955b23c407a8ed8b3b51fc174a20694e1
- `labs/football/phase2/players.py` 91f698b72e33e84125f0599508c96d23019636897f697f1ab791f876c62e88ae
- `labs/football/phase2/players_config.json` 136208bf925de704ee693cba7e10de82445ba8ae7557dd042969d4c7c658428f
- `labs/football/phase2/table.py` 5fcfa41784f899f15261d569d43a60ed652c959f920962a07ed7388febfaf49a
- `labs/football/phase4/player/frozen/prod/manifest_lines.jsonl` 22ae4ce4d3aab70f5d4aaa0263472d8006229393d991eb5e5468287e32707030
- `labs/football/players.py` 925016d48f4b8fc3bf0eae4a429b096da2cde6cf554d0af47f242037e05151d3
- `labs/football/prospective.py` 3109af1224fd7feedb07f4e4b6ec449dcec777667af23e1353328a0655883415

## Notes (identification, limits)
- Identified from the imports of `labs/football/prospective.py` (VERSION = "nfl-v2.0"): `labs/football/games.py` (FULL, TOTAL feature sets, `build`, `xgb`), `labs/football/features.py`, and the Phase II player stack
  (`labs/football/phase2/forecast_players.py` -> `players.py`, `table.py`, `common.py`) with `players_config.json`. `labs/football/forecast.py`, `labs/football/players.py`, `discrete_margin.json`, `config.json`, `games_config.json` are hashed as well because they
  configure or sit next to that path (forecast.py is the legacy nfl-gamemodel-v1.0 route). Nothing was edited; this file only records hashes.
- The plugin refits logistic/ridge/xgboost coefficients at run time on seasons < 2026 (walk-forward as tested), so the hash fixes code, configuration and the training-source manifest lines
  as they stood at the freeze time (listing in `frozen/prod/manifest_lines.jsonl`; `/p4/` and `/refresh/` downloads excluded), not fitted coefficients. Refresh files created by the daily cycle are therefore not part of the hash.
- Supporting experiments: NFL-E02, E05, E06 (game), NFL-E12..E20 (players); audit statuses in `research/MODEL_DESIGNATIONS.md`. Any later edit to a listed file is a new spec and needs a new model_version.
