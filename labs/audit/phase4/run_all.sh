#!/bin/sh
cd 
for m in rescore_nfl4 keynum_audit leak_opp shuffle_abl; do
  echo "== $m"; uv run python -m labs.audit.phase4.$m 2>&1 | tail -60
done
