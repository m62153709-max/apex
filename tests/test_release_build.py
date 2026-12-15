"""Scanner, scrubber and builder safety tests with synthetic fixtures only (no real secrets or personal data)."""
import json
import subprocess
from pathlib import Path

import pytest

from ops.release import build_public as B

FAKE_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"          # synthetic, assembled so this file does not itself look like a key
FAKE_GH = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
USER = "jdoe_synthetic"


def rules(findings):
    return {f.rule for f in findings}


def scan(text, ids=(USER,), allowed=("*@example.com",)):
    return B.scan_text("x.txt", text, list(ids), list(allowed))


# ------------------------------------------------------------------ scrubber
def test_scrub_project_path_becomes_relative():
    t, n = B.scrub_text(f'open("/Users/{USER}/Projects/APEX/artifacts/x.json")')
    assert t == 'open("artifacts/x.json")' and n == 1


def test_scrub_bare_project_root_and_cd():
    t, _ = B.scrub_text(f"cd /Users/{USER}/Projects/APEX\n")
    assert t == "cd \n" or t.startswith("cd")
    assert USER not in t


def test_scrub_generic_home_to_tilde_and_linux_windows():
    t, n = B.scrub_text(f"/Users/{USER}/.cache/x /home/{USER}/y C:\\Users\\{USER}\\z")
    assert USER not in t and n == 3 and "~/.cache/x" in t


def test_scrub_literal_replacements():
    t, n = B.scrub_text("mail a@b.org now", {"a@b.org": "the site contact"})
    assert t == "mail the site contact now" and n == 1


# ------------------------------------------------------------------ scanner
@pytest.mark.parametrize("text,rule", [
    (f"key = {FAKE_KEY}", "secret:aws_access_key"),
    (f"t = '{FAKE_GH}'", "secret:github_token"),
    ("-----BEGIN RSA PRIVATE KEY-----", "secret:private_key_block"),
    ('api_key = "abcdefghijklmnop1234"', "secret:assigned_secret"),
    ("Authorization: Bearer abcdefghijklmnopqrstuvwx", "secret:bearer_token"),
    ("sk-" + "x" * 30, "secret:openai_style_key"),
])
def test_secret_patterns_detected(text, rule):
    assert rule in rules(scan(text))


def test_email_blocked_unless_allowed():
    assert "email" in rules(scan("contact me@private.net"))
    assert "email" not in rules(scan("see dev@example.com"))
    assert "email" not in rules(scan("pytest.mark.parametrize and @decorator, npm i react@19.1.0"))


def test_identifier_and_absolute_path_detected_without_echoing_value():
    f = scan(f"path /Users/{USER}/foo")
    assert {"absolute_home_path", "personal_identifier"} <= rules(f)
    assert all(USER not in str(x) for x in f)


def test_clean_text_has_no_findings():
    assert scan("def f(x):\n    return x + 1  # nothing to see\nroot = Path(__file__).parent\n") == []


# ------------------------------------------------------------------ globs
def test_glob_semantics():
    m = B.Matcher(["a/**", "*.md", "**/x.py", "d/*.json"])
    assert m("a/b/c.txt") and m("README.md") and not m("sub/README.md")
    assert m("x.py") and m("p/q/x.py") and m("d/f.json") and not m("d/e/f.json")


# ------------------------------------------------------------------ builder
def make_repo(tmp_path, files):
    root = tmp_path / "src"
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content if isinstance(content, bytes) else content.encode())
    return root


MANIFEST = {
    "max_file_bytes": 100, "size_overrides": {"big_ok.md": 1000},
    "include": ["**/*.md", "**/*.py", "**/*.json", "data/manifests/*.jsonl"],
    "exclude": ["data/raw/**", "**/*.log", "private/**"],
    "forbidden_in_output": ["data/raw"], "forbidden_suffixes": [".parquet"],
    "json_transforms": {"export/p.json": {"set": {"games": []}}},
    "text_replacements": {}, "allowed_email_patterns": ["*@example.com"], "text_extensions": [".md", ".py", ".json", ".jsonl"],
}


def run_build(root, out, manifest=MANIFEST, **kw):
    kw.setdefault("identifiers", [USER])
    return B.build(root, out, manifest, **kw)


def test_build_copies_whitelist_only_and_scrubs(tmp_path):
    root = make_repo(tmp_path, {
        "a.md": "hello", "code.py": f'P = "/Users/{USER}/Projects/APEX/data/x"\n',
        "data/raw/big.csv": "zzz", "run.log": "log", "private/n.md": "secret notes", "skip.bin": "b",
        "export/p.json": json.dumps({"summary": 1, "games": [1, 2]}),
        "big.md": "x" * 500, "big_ok.md": "y" * 500, "data/manifests/m.jsonl": '{"url": "u"}\n',
    })
    out = tmp_path / "out"
    rep = run_build(root, out, do_git=False)
    assert not rep.findings
    names = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}
    assert {"a.md", "code.py", "big_ok.md", "export/p.json", "data/manifests/m.jsonl", B.SENTINEL} <= names
    assert not ({"run.log", "skip.bin", "big.md", "data/raw/big.csv", "private/n.md"} & names)
    assert (out / "code.py").read_text() == 'P = "data/x"\n'
    assert json.loads((out / "export/p.json").read_text()) == {"summary": 1, "games": []}
    assert [e["path"] for e in rep.excluded_large] == ["big.md"]


def test_build_fails_and_leaves_no_tainted_files(tmp_path):
    root = make_repo(tmp_path, {"ok.md": "fine", "bad.py": f"K = '{FAKE_KEY}'\n"})
    out = tmp_path / "out"
    rep = run_build(root, out, do_git=False)
    assert "secret:aws_access_key" in rules(rep.findings)
    assert not any(p.name == "bad.py" for p in out.rglob("*"))
    assert all(FAKE_KEY not in str(f) for f in rep.findings)


def test_build_blocks_email_and_identifier(tmp_path):
    root = make_repo(tmp_path, {"a.md": "ping someone@private.net", "b.md": f"made by {USER}"})
    rep = run_build(root, tmp_path / "out", do_git=False)
    assert {"email", "personal_identifier"} <= rules(rep.findings)


def test_build_refuses_foreign_directory(tmp_path):
    root = make_repo(tmp_path, {"a.md": "x"})
    out = tmp_path / "precious"
    out.mkdir(); (out / "keep.txt").write_text("do not delete")
    with pytest.raises(SystemExit):
        run_build(root, out, do_git=False)
    assert (out / "keep.txt").read_text() == "do not delete"


def test_build_refuses_unsafe_locations(tmp_path):
    root = make_repo(tmp_path, {"a.md": "x"})
    for bad in (root, root / "sub", tmp_path, Path.home(), Path("/")):
        with pytest.raises(SystemExit):
            B.check_out_dir(bad, root)


def test_rebuild_replaces_previous_output(tmp_path):
    root = make_repo(tmp_path, {"a.md": "one", "gone.md": "x"})
    out = tmp_path / "out"
    run_build(root, out, do_git=False)
    (root / "gone.md").unlink(); (root / "a.md").write_text("two")
    run_build(root, out, do_git=False)
    assert (out / "a.md").read_text() == "two" and not (out / "gone.md").exists()


def test_git_init_uses_env_identity_and_does_not_commit(tmp_path, monkeypatch):
    monkeypatch.setenv("APEX_GIT_NAME", "Tester")
    monkeypatch.setenv("APEX_GIT_EMAIL", "t@users.noreply.github.com")
    root = make_repo(tmp_path, {"a.md": "x"})
    out = tmp_path / "out"
    run_build(root, out)
    g = lambda *a: subprocess.run(["git", "-C", str(out), *a], capture_output=True, text=True).stdout.strip()
    assert g("config", "--local", "user.name") == "Tester"
    assert g("config", "--local", "user.email") == "t@users.noreply.github.com"
    assert g("rev-parse", "--abbrev-ref", "HEAD") in ("main", "HEAD")
    assert g("status", "--porcelain").count(B.SENTINEL) == 0  # sentinel is excluded locally
    assert subprocess.run(["git", "-C", str(out), "rev-parse", "-q", "--verify", "HEAD"], capture_output=True).returncode != 0


def test_verify_output_flags_forbidden_content(tmp_path):
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/raw/x.txt").write_text("x")
    (tmp_path / "m.parquet").write_text("x")
    (tmp_path / ".env").write_text("A=1")
    (tmp_path / ".env.example").write_text("A=")
    got = rules(B.verify_output(tmp_path, MANIFEST, [], []))
    assert {"forbidden_suffix", "env_file"} <= got and any(r.startswith("forbidden_path") for r in got)
