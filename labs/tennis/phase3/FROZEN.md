# FROZEN spec tennis-p3-v1 (dynamic ability)
- spec_id: tennis-p3-v1; model_version proposal: tennis-v3.0-dyn (NOT in any prospective plugin; no audit yet).
- Experiments: TEN-E17..E26.
- Frozen at (UTC): 2026-12-15T18:50:04.152356+00:00
- Spec hash: 91c57b62def2b9f4a3d2e517a457474763787a2a22dac40f2a77df8cac346e82
- Training window end: 2023-12-31 for test fits (stack), ratings run chronologically through 2026-11 using pre-match state only.
- Hyper-parameter selection data: seasons 2014-2023 (ratings), 2021-2023 (logistic C, totals/sets settings). n_variants_tried about 720 per tour (see prereg).
- Primary metrics/baselines/min effects: research/reports/tennis_phase3_prereg.md.
- Training-data manifest: data/manifests/tennis.jsonl (TennisMyLife tmlweb 2000-2026; pre2000 archive for the older holdout only).

Listing:
data/processed/tennis_p3/phase3_config.json:0c96093e4f07c17dab836272f0d0fc7b51785adbca6ea89be1150aeea66e71ab
data/processed/tennis_p3/ratings_atp.json:4f47c3fb6afc82c62263183699c9ebbca111b591f464478a3699120ccf49f980
data/processed/tennis_p3/ratings_wta.json:b305b6a9c449ce2282c32b218ce38829bcca6bac458e1bfeae219002fd83fed9
labs/tennis/phase3/__init__.py:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
labs/tennis/phase3/ablate.py:2e2f1550f3ae702d44838513a7833eab2b62d455821360ef7e2f4432f94f60cb
labs/tennis/phase3/dyn.py:d3185a0175c7b062066219f7c0e379b23208e3c51b3f9decfa0aa61b89921b8c
labs/tennis/phase3/elo3.py:9b282cdc68a6d95feed327210b5df8ec13815a5fe2c24831dc57e92d2e92f684
labs/tennis/phase3/experiments.py:383c56a58b10ae2bb8123a7ef23c8f69a0cad75f02ed12d226de8ec8f8dd7555
labs/tennis/phase3/old.py:254446cd47c83a7862e1d22bd40e1317077f70ac21a8bfe86b9eb2c09eae3c68
labs/tennis/phase3/prep.py:3dd3ad8832bf44f981af900e62ce916e962baa05fa166871ad536f19403a0a3a
labs/tennis/phase3/search.py:13db05a40c61038e9555c5340a0170bec7bf65304a9ed743d1ea7df955bdebda
labs/tennis/phase3/sets.py:d2a2649108917addcfe17ea7ca858ae3dc2f0b6fe16b8c3c47bb634322c1ee42
labs/tennis/phase3/tune_ratings.py:9c3285acb3ec819c6c39c73c7b4ec26a67687170e581b3db7a0feecfe2a76ded
research/hypotheses/phase3_tennis.json:b081427dff84396c4d32883973189d84a82d4b422b8a57d77e4ccc8a5f0f066b
research/reports/tennis_phase3_prereg.md:764b7165eaa0502bcd95e136c5de11295054e5cb3332946785221733c3101d30
