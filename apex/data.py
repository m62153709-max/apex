"""Cached downloads with provenance. Never re-downloads an existing file."""
import hashlib, json, os, stat, time
from datetime import datetime, timezone
from pathlib import Path
import requests
from . import RAW, MANIFESTS, ROOT

UA = {"User-Agent": "apex-research/0.1"}
POLICY = ROOT / "ops" / "source_policy.json"


class SourcePaused(RuntimeError):
    """The host is listed in ops/source_policy.json; no automated request is made."""


def check_policy(url: str) -> None:
    from urllib.parse import urlparse
    if not POLICY.exists():
        return
    host = (urlparse(url).hostname or "").lower()
    for h, why in json.loads(POLICY.read_text()).get("paused_hosts", {}).items():
        if host == h or host.endswith("." + h):
            raise SourcePaused(f"SourcePaused: {host} - {why}")

def protect(path: Path, append_only: bool = False) -> None:
    """macOS user flags: uchg = cannot be modified, renamed or deleted; uappnd = append only."""
    if hasattr(os, "chflags"):
        os.chflags(path, os.stat(path).st_flags | (stat.UF_APPEND if append_only else stat.UF_IMMUTABLE))

def _record(sport, url, dest, source, license, content, **extra):
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    m = MANIFESTS / f"{sport}.jsonl"
    with open(m, "a") as f:
        f.write(json.dumps({"url": url, "path": str(dest.relative_to(ROOT)), "source": source, "license": license,
                            "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
                            "fetched_at": datetime.now(timezone.utc).isoformat(), **extra}) + "\n")
    protect(m, append_only=True)

def _recorded(sport, dest):
    m = MANIFESTS / f"{sport}.jsonl"
    return m.exists() and json.dumps(str(dest.relative_to(ROOT))) in m.read_text()

def fetch(url: str, rel: str, sport: str, source: str, license: str, pause: float = 0.2) -> Path:
    """Download url to data/raw/<sport>/<rel> once and record provenance. Raw files are immutable:
    to refresh a source, use a new (dated) rel."""
    dest = RAW / sport / rel
    if dest.exists() and dest.stat().st_size > 0:
        if not _recorded(sport, dest):
            _record(sport, url, dest, source, license, dest.read_bytes(), adopted="cached file without manifest line")
            protect(dest)
        return dest
    check_policy(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, headers=UA, timeout=180)
    r.raise_for_status()
    if not r.content:
        raise ValueError(f"empty response: {url}")
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    tmp.write_bytes(r.content)
    tmp.rename(dest)
    _record(sport, url, dest, source, license, r.content)
    protect(dest)
    time.sleep(pause)
    return dest
