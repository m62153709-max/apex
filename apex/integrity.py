"""Verify raw data against manifests, apply immutability flags, and pin dataset versions.

`python -m apex.integrity`            verify + protect
`python -m apex.integrity pin NAME`   also write data/manifests/versions/NAME.json
"""
import hashlib, json, sys
from . import MANIFESTS, RAW, ROOT
from .data import protect

def entries():
    out = {}
    for m in sorted(MANIFESTS.glob("*.jsonl")):
        for line in m.read_text().splitlines():
            r = json.loads(line)
            out.setdefault(r["path"], r)  # the first record is the baseline; later lines cannot replace it
    return out

def verify():
    e = entries()
    files = {str(p.relative_to(ROOT)) for p in RAW.rglob("*") if p.is_file() and p.suffix != ".part"}
    changed = [k for k, r in e.items() if k in files and hashlib.sha256((ROOT / k).read_bytes()).hexdigest() != r["sha256"]]
    for v in (MANIFESTS / "versions").glob("*.json"):
        for k, sha in json.loads(v.read_text()).items():
            if k in files and k not in changed and hashlib.sha256((ROOT / k).read_bytes()).hexdigest() != sha:
                changed.append(k)
    return {"files": len(files), "missing": sorted(set(e) - files), "unrecorded": sorted(files - set(e)), "changed": changed}

def main():
    v = verify()
    print({k: (x if k == "files" else len(x)) for k, x in v.items()})
    for k in entries():
        if (ROOT / k).exists() and k not in v["changed"]:
            protect(ROOT / k)
    for m in MANIFESTS.glob("*.jsonl"):
        protect(m, append_only=True)
    if len(sys.argv) > 2 and sys.argv[1] == "pin":
        d = MANIFESTS / "versions"
        d.mkdir(exist_ok=True)
        out = d / f"{sys.argv[2]}.json"
        assert not out.exists(), "dataset versions are immutable"
        out.write_text(json.dumps({k: r["sha256"] for k, r in sorted(entries().items())}, indent=0))
    assert not v["missing"] and not v["changed"], v

if __name__ == "__main__":
    main()
