# FROZEN nfl-p4-info-opp

- spec_id: nfl-p4-info-opp
- model_version: nfl-p4-ctxbase-1 (research only, not in the ledger)
- frozen_at_utc: 2026-12-16T05:00:46.139846+00:00
- **spec hash (sha256 of sorted path:sha256 listing): `68c5d14f3ea540b43c86bb5c8e98711ce53ac70cd22f872229658efd86111c9e`**
- manifest lines hashed: 120 (data/manifests/nfl.jsonl, training-source entries, listing in frozen/info/manifest_lines.jsonl)
- description: Context-aware equally tuned baseline (E42-E49) and opponent-adjusted variants (E50); challenger = frozen Phase III structural simulator (sim_final_*). Training 2013..season-1, selection 2018-2021 only, test 2022-2026 (L0, seen). Primary metric quantile CRPS (conditional on playing). Baselines: Phase III tuned baseline AND ctx baseline (strongest simple model), both frozen. Minimum effects 1% (E42-E48, E49-E?) and 0.5% (opponent).
- missing (not hashed): []

## File hashes

- `data/processed/football_p3/workload/baseline_config.json` 4e8c403e335d98d664ee6ce5f5f0161db910671ba823c009c1c3e7e87232db59
- `data/processed/football_p4/ctx_config.json` d4208bb7bf9fe54b7d686604a150d02bb5ffe9be5de821bbabbcffd234ac4f2d
- `data/processed/football_p4/opp_config.json` fc53abd64528923d40f0b1a37ff041fecf40fd0ac05e632ce0cb1ea71028b4f0
- `data/processed/football_p4/opp_ref.json` d6acc124ce2bcea72709be17dc020de7d0858637d76fb21a87d6afacd5b6a49c
- `labs/football/phase3/workload/baseline.py` 15b788df321cdde0ff1b39f1f0a057487e06e030105a6a815ce68c1c37a0f3cb
- `labs/football/phase3/workload/common.py` 85bb1c3f8a065a2124274050842651e2f167bdacdf7e9d1b52d0a6014fd777ca
- `labs/football/phase3/workload/data.py` f153d2cccb283ede5d45034460b24455da93ed8018e0cdfffb776741c68e20b0
- `labs/football/phase3/workload/model.py` cfdfcae70bba06df49e3486e9434ff26140bf85afeb190e56b6df424f70bb7e2
- `labs/football/phase3/workload/run.py` 1b2cbd586d622805bcad90b397db1c01896eb970ce822e43ef8f61e1145858b6
- `labs/football/phase4/player/common4.py` edf397f88f304102c0c49f7e05074665bb979cef700aa4cff2dfffd6df3dd42b
- `labs/football/phase4/player/ctxbase.py` 12f1e3b4facabe00d29ef77bcfc4ed2726a0b5b5b1d1ca6d66994112453e3f99
- `labs/football/phase4/player/frozen/info/manifest_lines.jsonl` 22ae4ce4d3aab70f5d4aaa0263472d8006229393d991eb5e5468287e32707030
- `labs/football/phase4/player/oppadj.py` abfc7597510640d2067e7ea733f00ca7c771048265d1f38b6cbe94602c85e979
- `labs/football/phase4/player/oppstate.py` 792d67f89aa4cf7e8e27d1e7a7e94d49d1e5645e9304944369e7c26a4c0cb0af
- `labs/football/phase4/player/run_info.py` e4dac9763e0ef84534375f9776cf94c7e916c2f3b9238ae78fa57ae7b3cae823
- `labs/football/phase4/player/variants.py` 458af7179ce9bfc292913ca347938fb84261699bf2540d826f2d3113cdedb7fc
