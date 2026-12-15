"""Build the sanitized public-release repository from the private research repo.

    uv run python ops/release/build_public.py [--out DIR] [--manifest FILE] [--no-git] [--dry-run]

Safe and re-runnable: only copies files whitelisted in ops/release/manifest.json, rewrites local absolute paths to
relative or placeholder forms, FAILS LOUDLY if a secret-like pattern, an email address, a personal identifier or a
forbidden file remains, enforces a per-file size limit, then (re)initialises a fresh git repository in the output
directory. It never commits or pushes. It never deletes anything outside the output directory, and refuses to touch
an existing directory that was not produced by a previous build (marked by a .apex-public-build sentinel).

Environment: APEX_GIT_NAME (default "APEX"), APEX_GIT_EMAIL (default a GitHub no-reply style placeholder),
APEX_SCRUB_EXTRA (comma separated extra personal strings that must not appear in the output).
This file must contain no personal identifiers: they are discovered at run time (home directory name, git author
emails of the private repo, machine name) and never written to the report.
"""
from __future__ import annotations

import argparse, fnmatch, getpass, json, os, re, shutil, subprocess, sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SENTINEL = ".apex-public-build"
DEFAULT_NAME, DEFAULT_EMAIL = "APEX", "apex-research@users.noreply.github.com"
PRUNE_DIRS = {"node_modules", ".venv", ".git", "__pycache__", ".next", ".pytest_cache", ".mypy_cache", ".ruff_cache"}

# ---------------------------------------------------------------- patterns (names only are ever reported)
SECRET_PATTERNS = {
    "aws_access_key": r"AKIA[0-9A-Z]{16}",
    "github_token": r"gh[pousr]_[A-Za-z0-9]{30,}",
    "github_pat": r"github_pat_[A-Za-z0-9_]{30,}",
    "slack_token": r"xox[abprs]-[A-Za-z0-9-]{10,}",
    "openai_style_key": r"\bsk-[A-Za-z0-9_-]{20,}",
    "google_api_key": r"AIza[0-9A-Za-z_-]{35}",
    "private_key_block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "bearer_token": r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}",
    "jwt": r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.",
    "assigned_secret": r"(?i)\b(api[_-]?key|secret|token|passwd|password|authorization|x-api-key)\b[\"']?\s*[:=]\s*[\"'][^\"'\s]{12,}[\"']",
    "monid_credential": r"(?i)monid[_-]?(api)?[_-]?(key|token|secret)\s*[:=]\s*\S{8,}",
}
EMAIL_RE = re.compile(r"(?<![\w.%+-])[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
# absolute local paths (macOS, Linux, Windows). Order matters: project root first, then generic home.
PROJECT_PATH_RE = re.compile(r"(?:/Users|/home)/[^/\s\"'`:;,)]+/(?:[^/\s\"'`]+/)*?APEX(?:-public)?(?=/|\b)/?")
HOME_PATH_RE = re.compile(r"(?:/Users|/home)/[^/\s\"'`:;,)]+(?=/|\b)")
WIN_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"'`]+")
ANY_ABS_HOME_RE = re.compile(r"(?:/Users/[^/\s\"'`]+|/home/[^/\s\"'`]+|[A-Za-z]:\\Users\\[^\\\s\"'`]+)")
# system / tool paths that legitimately contain "/Users/Shared" style names are not expected; keep strict.


@dataclass
class Finding:
    rule: str
    file: str
    line: int

    def __str__(self):  # never includes the matched value
        return f"{self.file}:{self.line}: {self.rule}"


@dataclass
class Report:
    copied: int = 0
    bytes: int = 0
    excluded_large: list = field(default_factory=list)
    rewritten: dict = field(default_factory=dict)
    skipped_symlinks: list = field(default_factory=list)
    findings: list = field(default_factory=list)
    transforms: list = field(default_factory=list)


# ---------------------------------------------------------------- glob handling
def glob_to_regex(g: str) -> re.Pattern:
    i, out = 0, ""
    while i < len(g):
        c = g[i]
        if g[i:i + 3] == "**/":
            out += "(?:.*/)?"; i += 3
        elif g[i:i + 2] == "**":
            out += ".*"; i += 2
        elif c == "*":
            out += "[^/]*"; i += 1
        elif c == "?":
            out += "[^/]"; i += 1
        else:
            out += re.escape(c); i += 1
    return re.compile("^" + out + "$")


class Matcher:
    def __init__(self, globs):
        self.res = [glob_to_regex(g) for g in globs]

    def __call__(self, rel: str) -> bool:
        return any(r.match(rel) for r in self.res)


# ---------------------------------------------------------------- scrubbing and scanning
def scrub_text(text: str, replacements: dict | None = None) -> tuple[str, int]:
    """Rewrite local absolute paths to relative/placeholder forms and apply literal replacements."""
    n = 0

    def proj(m):
        nonlocal n; n += 1
        return ""  # path inside the repo -> relative to repository root
    text = PROJECT_PATH_RE.sub(proj, text)

    def home(m):
        nonlocal n; n += 1
        return "~"
    text = HOME_PATH_RE.sub(home, text)
    text, k = WIN_PATH_RE.subn("~", text); n += k
    for old, new in (replacements or {}).items():
        if old.startswith("re:"):  # regex form keeps the literal out of the (published) manifest
            text, k = re.subn(old[3:], new, text); n += k
        elif old in text:
            n += text.count(old); text = text.replace(old, new)
    return text, n


def email_allowed(addr: str, allowed: list[str]) -> bool:
    return any(fnmatch.fnmatch(addr.lower(), p.lower()) for p in allowed)


def scan_text(rel: str, text: str, identifiers: list[str], allowed_emails: list[str]) -> list[Finding]:
    """Return findings (rule names and locations only, never the matched value)."""
    out: list[Finding] = []
    comp = {k: re.compile(v) for k, v in SECRET_PATTERNS.items()}
    ids = [i.lower() for i in identifiers if i]
    for ln, line in enumerate(text.splitlines(), 1):
        for name, rx in comp.items():
            if rx.search(line):
                out.append(Finding(f"secret:{name}", rel, ln))
        for m in EMAIL_RE.finditer(line):
            if not email_allowed(m.group(0), allowed_emails):
                out.append(Finding("email", rel, ln))
        if ANY_ABS_HOME_RE.search(line):
            out.append(Finding("absolute_home_path", rel, ln))
        low = line.lower()
        for ident in ids:
            if ident in low:
                out.append(Finding("personal_identifier", rel, ln))
    return out


def discover_identifiers(root: Path = ROOT) -> list[str]:
    """Personal strings to block, discovered at run time (never stored in the repo or the report)."""
    ids: set[str] = set()
    try:
        ids.add(Path.home().name)
        ids.add(getpass.getuser())
    except Exception:
        pass
    for args in (["log", "--all", "--format=%ae%n%ce"], ["config", "user.email"], ["config", "--global", "user.email"]):
        try:
            r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=60)
            ids.update(x.strip() for x in r.stdout.splitlines() if "@" in x)
        except Exception:
            pass
    try:
        r = subprocess.run(["scutil", "--get", "ComputerName"], capture_output=True, text=True, timeout=10)
        ids.add(r.stdout.strip())
    except Exception:
        pass
    ids.update(x.strip() for x in os.environ.get("APEX_SCRUB_EXTRA", "").split(",") if x.strip())
    # drop strings too short to be meaningful and noreply placeholders
    return sorted(i for i in ids if len(i) >= 5 and "noreply" not in i.lower())


# ---------------------------------------------------------------- build steps
def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text())


def check_out_dir(out: Path, root: Path) -> None:
    out = out.resolve(); root = root.resolve()
    if out == Path("/") or out == Path.home().resolve() or out == root or root.is_relative_to(out) or out.is_relative_to(root):
        raise SystemExit(f"refusing unsafe output directory: {out}")
    if out.exists():
        if not out.is_dir():
            raise SystemExit(f"output path exists and is not a directory: {out}")
        if any(out.iterdir()) and not (out / SENTINEL).is_file():
            raise SystemExit(f"output directory exists and is not a previous build (no {SENTINEL}); aborting: {out}")


def has_commits(out: Path) -> bool:
    if not (out / ".git").exists():
        return False
    r = subprocess.run(["git", "-C", str(out), "rev-parse", "--verify", "-q", "HEAD"], capture_output=True)
    return r.returncode == 0


def wipe_children(out: Path, keep_git: bool) -> None:
    """Delete previous build contents strictly inside `out` (symlinks are unlinked, never followed)."""
    out = out.resolve()
    for child in list(out.iterdir()):
        if keep_git and child.name == ".git":
            continue
        real_parent = child.parent.resolve()
        if real_parent != out:
            raise SystemExit(f"internal safety check failed for {child}")
        if child.is_symlink() or child.is_file():
            child.unlink()
        else:
            shutil.rmtree(child)


def walk_candidates(root: Path, include: Matcher, exclude: Matcher):
    for dirpath, dirs, files in os.walk(root, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root)
        rel_dir = "" if rel_dir == "." else rel_dir.replace(os.sep, "/")
        keep = []
        for d in sorted(dirs):
            if d in PRUNE_DIRS:
                continue
            rd = f"{rel_dir}/{d}" if rel_dir else d
            if exclude(rd + "/__probe__"):  # prunes e.g. data/raw (8 GB) without descending
                continue
            keep.append(d)
        dirs[:] = keep
        for f in sorted(files):
            rel = f"{rel_dir}/{f}" if rel_dir else f
            yield rel, Path(dirpath) / f


def is_text_file(path: Path, text_exts: set[str]) -> bool:
    if path.suffix.lower() in text_exts or path.name in {".gitignore", ".env.example", ".gitattributes"}:
        try:
            path.read_bytes().decode("utf-8")
            return True
        except UnicodeDecodeError:
            return False
    return False


def apply_json_transform(text: str, spec: dict) -> str:
    obj = json.loads(text)
    for k in spec.get("drop", []):
        obj.pop(k, None)
    for dotted in spec.get("drop_paths", []):  # e.g. "simulator.players": per-player tables are not published
        cur = obj
        *parents, last = dotted.split(".")
        for part in parents:
            cur = cur.get(part) if isinstance(cur, dict) else None
        if isinstance(cur, dict):
            cur.pop(last, None)
    pats = [re.compile(x, re.I) for x in spec.get("drop_tables_title_regex", [])]
    if pats and isinstance(obj.get("tables"), list):
        obj["tables"] = [t for t in obj["tables"] if not any(r.search(str(t.get("title", ""))) for r in pats)]
    for k, v in spec.get("set", {}).items():
        obj[k] = v
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"


def build(root: Path, out: Path, manifest: dict, do_git: bool = True, dry_run: bool = False,
          identifiers: list[str] | None = None) -> Report:
    rep = Report()
    include, exclude = Matcher(manifest["include"]), Matcher(manifest["exclude"])
    max_bytes = int(manifest.get("max_file_bytes", 2_000_000))
    overrides = manifest.get("size_overrides", {})
    text_exts = {e.lower() for e in manifest.get("text_extensions", [])}
    repl = manifest.get("text_replacements", {})
    allowed = manifest.get("allowed_email_patterns", [])
    ids = discover_identifiers(root) if identifiers is None else identifiers

    check_out_dir(out, root)
    keep_git = has_commits(out)
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
        wipe_children(out, keep_git)
        if (out / ".git").exists() and not keep_git:
            shutil.rmtree(out / ".git")

    for rel, src in walk_candidates(root, include, exclude):
        if not include(rel) or exclude(rel):
            continue
        if src.is_symlink():
            rep.skipped_symlinks.append(rel); continue
        size = src.stat().st_size
        if size > overrides.get(rel, max_bytes):
            rep.excluded_large.append({"path": rel, "bytes": size}); continue
        dest = out / rel
        if is_text_file(src, text_exts):
            text = src.read_text(encoding="utf-8")
            if rel in manifest.get("json_transforms", {}):
                text = apply_json_transform(text, manifest["json_transforms"][rel]); rep.transforms.append(rel)
            text, n = (text, 0) if rel in manifest.get("scrub_exempt", []) else scrub_text(text, repl)
            if n:
                rep.rewritten[rel] = n
            found = scan_text(rel, text, ids, allowed)
            exempt = manifest.get("scan_exempt_rules", {}).get(rel, [])  # synthetic fixtures only
            rep.findings += [f for f in found if not any(fnmatch.fnmatch(f.rule, pat) for pat in exempt)]
            data = text.encode("utf-8")
        else:
            data = src.read_bytes()
            low = data.lower()
            for ident in ids:
                if ident.lower().encode() in low:
                    rep.findings.append(Finding("personal_identifier(binary)", rel, 0))
        rep.copied += 1; rep.bytes += len(data)
        if not dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            shutil.copymode(src, dest)  # mode bits only: no macOS immutable flags are carried over

    if not dry_run:
        rep.findings += verify_output(out, manifest, ids, allowed, scan_content=False)
        (out / SENTINEL).write_text(json.dumps({"tool": "ops/release/build_public.py",
                                                 "built_at": datetime.now(timezone.utc).isoformat(),
                                                 "files": rep.copied}, indent=1))
        if rep.findings:
            wipe_children(out, keep_git=True)  # never leave a tainted tree behind (sentinel is removed too)
            (out / SENTINEL).write_text("{}")
        elif do_git:
            init_git(out, keep_git)
    return rep


def verify_output(out: Path, manifest: dict, ids, allowed, scan_content=True) -> list[Finding]:
    """Structural checks on the output tree: forbidden dirs/suffixes, symlinks, oversized files."""
    bad: list[Finding] = []
    forb = manifest.get("forbidden_in_output", []); suff = tuple(manifest.get("forbidden_suffixes", []))
    for dirpath, dirs, files in os.walk(out):
        if ".git" in dirs:
            dirs.remove(".git")
        rd = os.path.relpath(dirpath, out).replace(os.sep, "/")
        for name in dirs + files:
            rel = name if rd == "." else f"{rd}/{name}"
            for f in forb:
                if rel == f or rel.startswith(f + "/") or name == f.split("/")[-1] and "/" not in f:
                    if name != ".env.example":
                        bad.append(Finding(f"forbidden_path:{f}", rel, 0))
        for name in files:
            rel = name if rd == "." else f"{rd}/{name}"
            p = Path(dirpath) / name
            if name.endswith(suff):
                bad.append(Finding("forbidden_suffix", rel, 0))
            if p.is_symlink():
                bad.append(Finding("symlink", rel, 0))
            if name.startswith(".env") and name != ".env.example":
                bad.append(Finding("env_file", rel, 0))
    return bad


def init_git(out: Path, existing: bool) -> None:
    name = os.environ.get("APEX_GIT_NAME", DEFAULT_NAME)
    email = os.environ.get("APEX_GIT_EMAIL", DEFAULT_EMAIL)
    if not existing:
        subprocess.run(["git", "init", "-q", "-b", "main", str(out)], check=True)
    subprocess.run(["git", "-C", str(out), "config", "--local", "user.name", name], check=True)
    subprocess.run(["git", "-C", str(out), "config", "--local", "user.email", email], check=True)
    exc = out / ".git" / "info" / "exclude"
    exc.parent.mkdir(parents=True, exist_ok=True)
    if SENTINEL not in (exc.read_text() if exc.exists() else ""):
        with open(exc, "a") as f:
            f.write(f"\n{SENTINEL}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT.parent / "APEX-public"))
    ap.add_argument("--manifest", default=str(ROOT / "ops" / "release" / "manifest.json"))
    ap.add_argument("--no-git", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="scan and report only; write nothing")
    a = ap.parse_args(argv)
    manifest = load_manifest(Path(a.manifest))
    rep = build(ROOT, Path(a.out), manifest, do_git=not a.no_git, dry_run=a.dry_run)
    report = {"copied_files": rep.copied, "bytes": rep.bytes, "excluded_large": rep.excluded_large,
              "files_with_path_or_text_rewrites": len(rep.rewritten), "rewrites": rep.rewritten,
              "transforms": rep.transforms, "skipped_symlinks": rep.skipped_symlinks,
              "findings": [str(f) for f in rep.findings], "out": a.out if not a.dry_run else None}
    if not a.dry_run:
        (ROOT / "ops" / "release" / "last_build_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"files copied: {rep.copied}  bytes: {rep.bytes:,}  rewritten files: {len(rep.rewritten)}  "
          f"excluded for size: {len(rep.excluded_large)}")
    for e in rep.excluded_large:
        print(f"  too large, excluded: {e['path']} ({e['bytes']:,} bytes)")
    if rep.findings:
        print(f"\nBUILD FAILED: {len(rep.findings)} finding(s) (values are never printed):", file=sys.stderr)
        for f in rep.findings[:200]:
            print(f"  {f}", file=sys.stderr)
        return 1
    print("scan clean. " + ("Dry run: nothing written." if a.dry_run else f"Built {a.out}. Not committed, not pushed."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
