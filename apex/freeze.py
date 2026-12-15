"""Git-independent spec freezing (PROTOCOL_HOLDOUT.md): `python -m apex.freeze <out_dir> <file> [file ...]`.

Writes <out_dir>/FROZEN_HASHES.json (sha256 per file, sorted) and prints the spec hash = sha256 of the sorted
"path:sha256" listing. Paste the hash and listing into FROZEN.md. Never touches the ledger."""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

def file_hashes(paths) -> dict:
    return {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(map(str, paths))}

def spec_hash(hashes: dict) -> str:
    return hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(hashes.items())).encode()).hexdigest()

def freeze(out_dir, paths) -> dict:
    h = file_hashes(paths)
    res = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "files": h, "spec_hash": spec_hash(h)}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "FROZEN_HASHES.json").write_text(json.dumps(res, indent=1))
    return res

if __name__ == "__main__":
    r = freeze(sys.argv[1], sys.argv[2:])
    print(r["spec_hash"])
