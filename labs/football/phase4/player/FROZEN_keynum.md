# FROZEN nfl-p4-keynum

- spec_id: nfl-p4-keynum
- model_version: nfl-p4-keynum-1 (research only)
- frozen_at_utc: 2026-12-16T05:00:48.080334+00:00
- **spec hash (sha256 of sorted path:sha256 listing): `bf94f8419266a72811671f2b74b9c4895b21f3a6764f4ffe255ea94dabfbae45`**
- manifest lines hashed: 2 (data/manifests/nfl.jsonl, training-source entries, listing in frozen/keynum/manifest_lines.jsonl)
- description: Key-number pmf reweight fitted on 2008-2017 predictions of the QB-less filter (E36 recipe), frozen; one look on 2000-2002; comparators discretised Gaussian, Skellam, five-key model. Primary: log score, minimum -0.02.
- missing (not hashed): []

## File hashes

- `data/processed/football_p3/run_noqb_2017_oracle.pkl` 33c7e1136860403a48374ba9263eb548f2d2158ded2e9a76470ecad5d1442e75
- `data/processed/football_p3/theta_noqb_2017.json` 612e81d58aab273952d307da668ba71d245ad45b6c10371f2545458f1677c642
- `data/processed/football_p4/keynum_ratio.json` ed3065a3459aa78112274cd9edf4ec8d162d0a5799024c5627f0089c773e5226
- `labs/football/phase3/team/build.py` b207115fc6f9b11ae65108c4c9bdac31b7a272e49d113fd337351d2b50ec6531
- `labs/football/phase3/team/common3.py` 7188192f9f3cad9c1153d479d02ba656972e3ad169167c34039592adbc340dc9
- `labs/football/phase3/team/data.py` 03104de55db52df48e52ef556b3deb801266afaec274b705dfe9ed50b19567ed
- `labs/football/phase3/team/discrete.py` 1cf1ea642ea75a1550ba9406d08fa91efdcbad6673e54386de64ba472b3bc8df
- `labs/football/phase3/team/evalcore.py` dcdc7cbdad18d580d8b55a49093b615ead867e31e8888092109ad6e186cd5696
- `labs/football/phase3/team/fit.py` c66788ef8eb429fbd8559df3a9c3743054b39403618028b4b16dc03104a925c6
- `labs/football/phase3/team/qbcand.py` 9f08bbb69d600e76384b6dc08c8e47187f4605b68621ba64770be5b6beb9c2ff
- `labs/football/phase3/team/ssm.py` b171ed0a4f23e243fa68c2878a678446ca0587aaf314a3dc07e5525e92216f33
- `labs/football/phase4/player/common4.py` edf397f88f304102c0c49f7e05074665bb979cef700aa4cff2dfffd6df3dd42b
- `labs/football/phase4/player/frozen/keynum/manifest_lines.jsonl` 579cbbcab44d8bdeb4ba0bba61b3101034b449dc6868d94c92daae2c564330e2
- `labs/football/phase4/player/keynum.py` 8f728571f865a0381d6f2a1d4f10dd336ca83b3218471256128431217131aeb7
