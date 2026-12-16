# FROZEN spec mlb-p4-sim-v1 (event-level game simulator)
- Experiments: MLB-E26..E29 (test 2024-2026, SEEN data; 1990s team-level check is a separate one-look). Pre-registration: research/reports/mlb_tennis_phase4_prereg.md (+ section 5 amendments).
- Frozen at (UTC): 2026-12-16T06:16:19.553699+00:00
- Spec hash: e25b06b0f8edd3c73b37871ff913cb1d5149106c70828120427a3e100a36ca52
- Training: PA model, fixed effects, transitions, pitch pmfs, exit hazards 2016-2021; filter run through 2026 with strictly earlier days; selection (u, sigma_g) and recalibrations on validation 2022-2023.
- Chosen settings (validation): u=0 (no ability-uncertainty draws), sigma_g=0.06 (game-level on-base shock). N: val 1500; test full/S_only 3000, L_only/none 1500.
- n_variants_tried: 6 simulator settings + 600 team-baseline grid cells (log5, Pythagorean) + 4 information variants + recalibrations (extra-innings, stack) = see experiments json.
- No test-period game-level output (win probability, runs, margins) existed when frozen.
Listing:
data/processed/mlb_p3/e25/hp.json:f5148b01585f28a56d206d23d8eaf647007cc5ceafd847da3e287e5138e4557a
data/processed/mlb_p4/W1.npy:9d392fd1a86e9cdbf8037a1c788342812d055a8c7c78a0116a041f12ad72957d
data/processed/mlb_p4/config.json:51d57c8124f95211a2c4f5dcdccb2733eefed8ab87d856d066a429047f3bb9f8
data/processed/mlb_p4/games_test.npz:fe9886ae3a2a649385a79e7dc346360539f3adaf7da7c5be050b9c2e6d8285f5
data/processed/mlb_p4/parts.pkl:646f20a3cc19520069e16bba6ca9b7b78791f2330dd3224782a50d758d25f8f5
labs/baseball/phase4/build.py:f8eb71a2b0bd58c66c09cb25d1cd6ca9135f1ddb92d5416fdc30704be42ff447
labs/baseball/phase4/engine.py:153aece0ed431ac5d8742ecb1a469f16109a7c3bbbfef6ee1621ca321ff18d51
labs/baseball/phase4/era90.py:764d397612f5750ce1ddf411a1da5ac6848f7c1f7596880d718ba03474bc1e5d
labs/baseball/phase4/evaluate.py:11d9a2691b53b7de81bfee1e0666138b821d0d5fed085faa9657a74ed966eaff
labs/baseball/phase4/gameprep.py:59c96851d749c628887fab5f69758cf6a9141994a7a68fb0040a1ffbdbe6704b
labs/baseball/phase4/run_sims.py:40bea1707f49f187fd988adfb573ca2a8e4f0c1fd16921d6b905aa7390c92fae
labs/baseball/phase4/teambase.py:b5f0731e0dceffdbb4efe85182e7386a82fbe0d973ffdaa7c52c08d55a3ce034
labs/baseball/phase4/trans.py:ad1f8d5f9824e02936f4421efd2f5a39a1e5113397c9ca52634326d6eee63899
research/reports/mlb_tennis_phase4_prereg.md:a2810ab51f44d996945dc643b715971c6561aaea78a4b32facac2674cd69a304
