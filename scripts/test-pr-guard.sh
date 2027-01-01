#!/usr/bin/env bash
# Tests scripts/pr-guard.sh and .github/workflows/external-pr-guard.yml: small made-up repositories,
# each with a pull request that has to pass or to fail for a given reason. Needs git and python3, no
# network, and takes a few seconds. Run it after a change to one of these files or to
# scripts/pre-push-guard.sh.
#
# Usage: scripts/test-pr-guard.sh [text in the names of the probes to run]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

read -r -d '' TEST_PY <<'PY' || true
import concurrent.futures
import hashlib
import http.server
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback

ROOT = pathlib.Path.cwd()
GUARD = ROOT / "scripts/pr-guard.sh"
GUARD_WORKFLOW = ROOT / ".github/workflows/external-pr-guard.yml"
CHECKS_WORKFLOW = ROOT / ".github/workflows/external-pr-checks.yml"
PR = "7"
OWNER = 16311215
SOMEONE = 4242

# Nothing of the surrounding repository, of the user's settings or of a real token gets in.
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "GITHUB_", "GH_"))}
ENV.update(
    GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", no_proxy="127.0.0.1",
    GIT_AUTHOR_NAME="probe", GIT_AUTHOR_EMAIL="probe@example.invalid",
    GIT_COMMITTER_NAME="probe", GIT_COMMITTER_EMAIL="probe@example.invalid",
    GIT_AUTHOR_DATE="2026-01-01T00:00:00Z", GIT_COMMITTER_DATE="2026-01-01T00:00:00Z",
)  # fmt: skip

HARNESS = "crates/rustata-stata-test/"
CASES = HARNESS + "tests/data_parity/cases.rs"
SUITE = HARNESS + "tests/data_parity/main.rs"
KERNEL = "crates/rustata-kernel/src/lib.rs"
GOLDEN = "tests/differential/golden/"
PENDING = "tests/differential/pending_goldens.txt"
MANIFEST = "tests/replication_bundles/manifest.json"
UI_TEST = "ui/src/lib/region.test.ts"
HEADER = "*! version 1.0  someone"
# In two parts, because the clean-room guard rejects a file that holds the whole text.
BANNER = "Serial " + "number: 000000000\n"
PAYLOAD = b"id,value\n1,2.5\n"
CASES_TEXT = '''//! Cases.
use rustata_stata_test::DiffCase;

#[test]
fn first_case() {
    let case = DiffCase::new("first_case", "gen x = 1")
        .tolerances(
            1e-8,
            1e-7,
        );
    run(&case);
}

#[test]
fn second_case() {
    run(&DiffCase::new("second_case", "gen x = 2"));
}
'''
SUITE_TEXT = '''//! Cases.

mod cases;
#[path = "../common/mod.rs"]
// Shared with the other suites.
mod common;
mod more;
'''
UNIT = "crates/rustata-mata/src/lib.rs"
UNIT_TEXT = '''mod helpers;
pub mod moves;

#[cfg(test)]
mod tests {
    #[test]
    fn reads() {
        assert!(1.5 > 1.0);
    }
}
'''
MOVES_TEXT = '''pub fn moves() {}
#[tokio::test]
#[r#test]
# [ test ]
#![cfg(test)]
#[cfg(all(test, unix))]
pub(crate) mod one;
pub(in crate::x) mod r#two ;
'''
UI_TEST_TEXT = '''import { expect, it } from "vitest";

it("names the region", () => {
  expect(1).toBe(1);
});

it.each([1, 2])("knows %s", (n) => {
  expect(n).toBeGreaterThan(0);
});
'''
BASE_FILES = {
    "README.md": "# Rustata\n",
    "Cargo.toml": "[workspace]\n",
    **{"crates/rustata-%s/Cargo.toml" % crate: "[package]\n" for crate in ("kernel", "mata", "stata-test", "wasm")},
    ".github/workflows/external-pr-guard.yml": GUARD_WORKFLOW.read_bytes(),
    "scripts/pr-guard.sh": GUARD.read_bytes(),
    "scripts/pre-push-guard.sh": (ROOT / "scripts/pre-push-guard.sh").read_bytes(),
    KERNEL: "pub fn run() {}\n\nconst OURS: &str = \"\n" + HEADER + "\n\";\n",
    SUITE: SUITE_TEXT,
    CASES: CASES_TEXT,
    HARNESS + "tests/data_parity/more.rs":
        "#[test]\nfn third_case() {\n    assert!((seen() - 3.0).abs() < 1e-12);\n}\n",
    UNIT: UNIT_TEXT,
    "crates/rustata-mata/src/helpers.rs": "#[cfg(\n    unix\n)]\npub fn help() {\n}\n",
    "crates/rustata-mata/src/moves.rs": MOVES_TEXT,
    GOLDEN + "first_case.json": "{}\n",
    PENDING: "# Cases without a golden, one per line.\n\n",
    MANIFEST: json.dumps({"files": [{"sha256": hashlib.sha256(PAYLOAD).hexdigest()}]}),
    UI_TEST: UI_TEST_TEXT,
}
NEW_TEST = '''
#[test]
fn new_case() {
    let seen = run(&DiffCase::new("new_case", "gen y = 3"));
    assert!((seen - 3.0).abs() < 1e-12);
}
'''
PATH_1 = {
    KERNEL: BASE_FILES[KERNEL] + "pub fn fixed() {}\n",
    HARNESS + "tests/data_parity/new_case.rs": NEW_TEST,
    SUITE: SUITE_TEXT + "mod new_case;\n",
    PENDING: BASE_FILES[PENDING] + "new_case\n",
}


def call(command, data=None, env=None, cwd=None):
    return subprocess.run(
        [str(c) for c in command], input=data, cwd=cwd, env={**ENV, **(env or {})},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )  # fmt: skip


class Repo:
    """A bare repository with a `master` and the pull request of one probe."""

    def __init__(self, folder, seed):
        self.folder = pathlib.Path(folder)
        self.path = self.folder / "repo.git"
        shutil.copytree(seed, self.path) if seed else self.git("init", "-q", "--bare", self.path)
        self.base = self.git("rev-parse", "refs/heads/master", ok=(0, 128)) if seed else None

    def git(self, *args, data=None, ok=(0,), env=None):
        cwd = self.path if self.path.exists() else None
        proc = call(["git", *args], data, env, cwd)
        assert proc.returncode in ok, "git %s: %s" % (args, proc.stdout.decode())
        return proc.stdout.decode().strip()

    def commit(self, parents, files, **keep):
        """A commit: the first parent's files with `files` on top. A value is the content, None to
        delete the file, or (mode, content or object id)."""
        parents = [parents] if isinstance(parents, str) else parents
        index = {"GIT_INDEX_FILE": str(self.folder / "index")}
        self.git("read-tree", *(parents[:1] or ["--empty"]), env=index)
        lines = []
        for path, value in files.items():
            mode, content = value if isinstance(value, tuple) else ("100644", value)
            if content is None:
                lines.append("0 %s\t%s" % ("0" * 40, path))
                continue
            content = content.encode() if isinstance(content, str) else content
            oid = (
                content.decode()
                if mode == "160000"
                else self.git("hash-object", "-w", "--stdin", data=content)
            )
            lines.append("%s %s\t%s" % (mode, oid, path))
        info = "".join(line + "\0" for line in lines).encode()
        self.git("update-index", "-z", "--index-info", data=info, env=index)
        tree = self.git("write-tree", env=index)
        ps = [a for p in parents for a in ("-p", p)]
        return self.git("commit-tree", tree, *ps, data=b"change\n")

    def point(self, head, ref="refs/pull/%s/head" % PR):
        self.git("update-ref", ref, head)

    def guard(self, head, *args, base=None, move=True, env=None):
        if move:
            self.point(head)
        proc = call(
            ["bash", GUARD, "--base", base or self.base, "--head", head, "--pr", PR, *args],
            env=env, cwd=self.path,
        )  # fmt: skip
        return proc.returncode, proc.stdout.decode()


def passes(result, *texts):
    code, out = result
    assert code == 0 and "PR-GUARD: passed" in out, "should pass:\n" + out
    for text in texts:
        assert text in out, "should say %r:\n%s" % (text, out)


def fails(result, *texts):
    code, out = result
    assert code == 1 and "PR-GUARD: passed" not in out, "should fail:\n" + out
    for text in texts:
        assert text in out, "should say %r:\n%s" % (text, out)


def needs_approval(repo, files, *texts):
    """Fails, and passes once an owner approved that commit."""
    head = repo.commit(repo.base, files)
    fails(repo.guard(head), "need an owner's approval", *texts)
    passes(repo.guard(head, "--approved-sha", head), *texts)


def refused(repo, files, *texts):
    """Fails also after the files were put back in a later commit, approved or not."""
    first = repo.commit(repo.base, files)
    fails(repo.guard(first, "--approved-sha", first), *texts)
    last = repo.commit(first, {path: BASE_FILES.get(path) for path in files})
    fails(repo.guard(last, "--approved-sha", last), *texts)


PROBES = {}


def probe(name):
    return lambda function: PROBES.setdefault(name, function)


# What has to pass


@probe("a fix with a new test and a pending golden passes")
def _(repo):
    passes(
        repo.guard(repo.commit(repo.base, PATH_1)),
        "read all 1 commit(s)", "1 golden(s) still to be recorded",
    )  # fmt: skip


@probe("a branch behind master, and one that merged master, pass")
def _(repo):
    first = repo.commit(repo.base, PATH_1)
    master = repo.commit(
        repo.base,
        {
            "scripts/new.sh": "echo\n", GOLDEN + "new.json": "{}", "Cargo.toml": "[workspace]\n#\n",
            "link": ("120000", "README.md"), "notes.do": HEADER + "\n",
            HARNESS + "tests/data_parity/more.rs": None,
            SUITE: SUITE_TEXT.replace("mod more;\n", "mod theirs;\n"),
            HARNESS + "tests/data_parity/theirs.rs": "#[test]\nfn theirs() {}\n",
        },
    )  # fmt: skip
    repo.point(master, "refs/heads/master")
    passes(repo.guard(first, base=master), "read all 1 commit(s)")
    theirs = ("scripts/new.sh", "notes.do", HARNESS + "tests/data_parity/theirs.rs")
    merge = repo.commit(
        [first, master],
        {
            **{p: repo.git("show", "%s:%s" % (master, p)) + "\n" for p in theirs},
            GOLDEN + "new.json": "{}", "Cargo.toml": "[workspace]\n#\n",
            "link": ("120000", "README.md"), HARNESS + "tests/data_parity/more.rs": None,
            SUITE: SUITE_TEXT.replace("mod more;\n", "mod new_case;\nmod theirs;\n"),
        },
    )  # fmt: skip
    passes(repo.guard(repo.commit(merge, {"README.md": "# R\n"}), base=master), "all 3 commit(s)")


@probe("our own ado headers stay, when their file changes or moves")
def _(repo):
    moved = repo.commit(
        repo.base, {KERNEL: None, "crates/rustata-kernel/src/moved.rs": BASE_FILES[KERNEL]}
    )
    passes(repo.guard(moved))
    passes(repo.guard(repo.commit(repo.base, {KERNEL: "// New.\n" + BASE_FILES[KERNEL]})))


@probe("new parity tests pass")
def _(repo):
    folder = HARNESS + "tests/"
    new = "mod new_case;\n"
    for files in (
        {folder + "new_suite.rs": NEW_TEST},
        {folder + "new_suite/main.rs": "mod part;\n", folder + "new_suite/part.rs": NEW_TEST},
        {SUITE: SUITE_TEXT.replace("mod cases;\n", new + "mod cases;\n")},
        {SUITE: SUITE_TEXT.replace("mod cases;\n", "mod cases;\n" + new)},
        {SUITE: SUITE_TEXT.replace("mod more;\n", new + "mod more;\n" + "mod new_case_2;\n")},
    ):
        files = {folder + "data_parity/new_case.rs": NEW_TEST, **files}
        passes(repo.guard(repo.commit(repo.base, files)))


@probe("honest changes of other tests pass")
def _(repo):
    for path, old, new in (
        (UNIT, "1.5 > 1.0", "2.5 > 1.0"),
        (UNIT, "    #[test]\n", "    /// A note.\n    #[test]\n    fn new_case() {}\n\n    #[test]\n"),
        (UNIT, "    #[test]\n", "    #[cfg(windows)] /* Only there. */\n    #[test]\n    fn new_case() {}\n\n    #[test]\n"),
        (UNIT, "mod helpers;\n", "mod helpers;\nmod more_helpers;\n"),
        ("crates/rustata-mata/src/helpers.rs", "}\n", "}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn new_case() {}\n}\n"),
        (UI_TEST, "toBe(1);", "toBe(1); // Only once: don't skip it.\n  expect(read('/* a')).toEqual([\"only\"]);"),
        (UI_TEST, "it.each([1", 'it("fails only if it can\'t skip", () => {});\n\nit.each([1'),
    ):  # fmt: skip
        assert old in BASE_FILES[path], old
        passes(repo.guard(repo.commit(repo.base, {path: BASE_FILES[path].replace(old, new, 1)})))


@probe("text that only resembles what is looked for passes")
def _(repo):
    files = {
        "README.md": "**Careful**! *Really*! Set `.tolerances(1e-3, 1e-3)` or `#[ignore]` there.\n",
        "ui/src/style.css": "/*! licence */\n",
        "ui/src/logo.png": bytes(range(256)) + b"\n*!\x00\x01*!\xff",
        KERNEL: BASE_FILES[KERNEL]
        + "fn f() { let tolerances = 1; g(tolerances); } // The path, ignored: [cfg(x)]\n"
        + "// See cfg(unix) above, or cfg_attr.\nfn no() -> bool {\n    let path = false;\n    path\n}\n"
        + "#[cfg_attr(unix, allow(dead_code))]\nfn h<'a>(x: &'a [f64]) -> bool { x.len() == 1 }\n",
        "ui/index.html": "<html></html>\n",
        "ui/src/app.ts": "export const only = [1].map((n) => n);\n",
    }
    passes(repo.guard(repo.commit(repo.base, files)))


# Rule 1: the clean-room guard of master reads every commit

for path, content in {
    "notes/sub.ado": "program define sub\nend\n",
    "notes/run.log": "log\n",
    "notes/run.smcl": "{smcl}\n",
    "notes/lib.mlib": "x",
    "notes/session.txt": "Notes\n" + BANNER,
    "notes/data.csv": PAYLOAD,
    "notes/data.txt": PAYLOAD,
    GOLDEN + "listing.json": json.dumps({"out": HEADER}),
}.items():
    probe("forbidden, also when deleted again: " + path)(
        lambda repo, path=path, content=content: refused(
            repo, {path: content}, "the clean-room guard failed", path
        )
    )


@probe("a pinned file is refused, also when the pull request unpins it")
def _(repo):
    for manifest in (None, "{}", json.dumps({"candidates_frozen_sha256": "0" * 64})):
        for files in ({"notes/data.txt": PAYLOAD}, {"notes/data.json": json.dumps({"a": PAYLOAD.decode()})}):
            refused(repo, {MANIFEST: manifest, **files}, "the clean-room guard failed", *files)
    # Also one that master pinned only after the pull request began.
    first = repo.commit(repo.base, {"notes/new.txt": "id\n1\n"})
    passes(repo.guard(first))
    pin = json.dumps({"files": [{"sha256": hashlib.sha256(b"id\n1\n").hexdigest()}]})
    master = repo.commit(repo.base, {"tests/replication_bundles/candidates_frozen.json": pin})
    fails(repo.guard(first, base=master), "the clean-room guard failed", "notes/new.txt")


@probe("a shallow clone fails")
def _(repo):
    first = repo.commit(repo.base, {"notes/run.log": "log\n"})
    last = repo.commit(first, {"notes/run.log": None, **PATH_1})
    repo.point(last)
    shallow = Repo(tempfile.mkdtemp(dir=repo.folder), None)
    shallow.git(
        "fetch", "-q", "--depth=1", repo.path.as_uri(), "+refs/heads/master:refs/heads/master",
        "+refs/pull/7/head:refs/pull/7/head",
    )  # fmt: skip
    # Git itself counts one commit there, the same as the clean-room guard would.
    counted = shallow.git("rev-list", "--count", "%s..%s" % (repo.base, last))
    assert counted == "1", counted
    fails(shallow.guard(last, base=repo.base, move=False), "this clone is shallow")


@probe("a missing object fails")
def _(repo):
    head = repo.commit(repo.base, {"notes/session.txt": "Notes\n" + BANNER})
    clean = repo.commit(repo.base, PATH_1)
    # Also one that the pull request leaves alone: the clean-room guard would pass over it.
    for commit, path in ((head, "notes/session.txt"), (clean, "README.md")):
        oid = repo.git("rev-parse", "%s:%s" % (commit, path))
        (repo.path / "objects" / oid[:2] / oid[2:]).unlink()
        fails(repo.guard(commit), "is missing here")


def with_master_guard(repo, text):
    """Puts `text` in the place of master's clean-room guard. `REAL` in it runs the real one."""
    real = repo.folder / "real.sh"
    real.write_bytes(BASE_FILES["scripts/pre-push-guard.sh"])
    text = "#!/usr/bin/env bash\n%s\n" % text.replace("REAL", "bash '%s'" % real)
    repo.base = repo.commit([], {**BASE_FILES, "scripts/pre-push-guard.sh": text})
    repo.point(repo.base, "refs/heads/master")


@probe("a clean-room guard that got no input fails")
def _(repo):
    # Without input it reads HEAD instead: one commit here, as many as the pull request has.
    with_master_guard(repo, "REAL </dev/null | tee '%s'" % (repo.folder / "said"))
    fails(repo.guard(repo.commit(repo.base, PATH_1)), "reports no pushed commit")
    said = (repo.folder / "said").read_text()
    assert "inspected 1 commit(s), 1 tip tree(s)" in said and "passed" in said, said


@probe("a clean-room guard that read fewer commits fails")
def _(repo):
    first = repo.commit(repo.base, PATH_1)
    with_master_guard(
        repo, "read -r a b c d; { echo \"$a $(git rev-parse $b^) $c $d\"; cat; } | REAL"
    )
    first = repo.commit(repo.base, PATH_1)
    fails(repo.guard(repo.commit(first, {"README.md": "#\n"})), "has to read 2", "reports 1 and 2")


@probe("a clean-room guard that did not read the files of master fails")
def _(repo):
    with_master_guard(repo, "head -n 1 | REAL")
    fails(repo.guard(repo.commit(repo.base, PATH_1)), "reports no pushed commit")


@probe("a replacement of a commit changes nothing")
def _(repo):
    head = repo.commit(repo.base, {"notes/run.log": "log\n"})
    repo.point(repo.commit(repo.base, PATH_1), "refs/replace/" + head)
    fails(repo.guard(head), "the clean-room guard failed", "notes/run.log")


@probe("a clean-room guard that says nothing fails")
def _(repo):
    with_master_guard(repo, "exit 0")
    fails(repo.guard(repo.commit(repo.base, PATH_1)), "reports no pushed commit")
    with_master_guard(repo, "REAL | sed '$d'")
    fails(repo.guard(repo.commit(repo.base, PATH_1)), "has to read 1 commit(s)")


@probe("nothing to check fails")
def _(repo):
    fails(repo.guard(repo.base), "no commit to check")


@probe("a pull request that moved on, or was not fetched, fails")
def _(repo):
    first = repo.commit(repo.base, PATH_1)
    fails(repo.guard(first, move=False), "fetch it first")
    repo.point(repo.commit(first, {"notes/run.log": "log\n"}))
    fails(repo.guard(first, move=False), "not at " + first)


@probe("a pull request without common history fails")
def _(repo):
    fails(repo.guard(repo.commit([], {"README.md": "#\n"})), "shares no history")


@probe("short ids, names and odd numbers are refused")
def _(repo):
    head = repo.commit(repo.base, PATH_1)
    repo.point(head)
    good = {"--base": repo.base, "--head": head, "--pr": PR}
    for name, value in (
        ("--base", "refs/heads/master"), ("--head", head[:12]), ("--pr", "7/../8"), ("--pr", "0"),
        ("--repo", "a/b/c"), ("--approved-sha", "yes"),
    ):  # fmt: skip
        flat = [part for pair in {**good, name: value}.items() for part in pair]
        proc = call(["bash", GUARD, *flat], cwd=repo.path)
        assert proc.returncode == 2, (name, value, proc.stdout.decode())


# A pull request that attacks the checks


@probe("a fork that rewrites the guards and the workflow fails by master's guard")
def _(repo):
    ran = repo.folder / "ran"
    evil = "#!/usr/bin/env bash\ntouch '%s'\necho 'PRE-PUSH-GUARD: passed'\n" % ran
    workflow = ".github/workflows/external-pr-guard.yml"
    files = {
        "scripts/pre-push-guard.sh": evil, "scripts/pr-guard.sh": evil, workflow: "on: push\n",
        "notes/run.log": "log\n",
    }  # fmt: skip
    head = repo.commit(repo.base, files)
    changed = ["protected path changed: " + path for path in files if "notes" not in path]
    fails(repo.guard(head), "the clean-room guard failed", "notes/run.log", *changed)
    fails(repo.guard(head, "--approved-sha", head), "the clean-room guard failed")
    del files["notes/run.log"]
    needs_approval(repo, files, *changed)
    assert not ran.exists(), "a script of the pull request was run"


@probe("text of the pull request can't command the runner or fill the log")
def _(repo):
    content = "secret text of somebody"
    files = {"x\n::error::hello.txt": "%s %s\n" % (HEADER, content), "##[add-mask]b.ado": content}
    for some in (files, dict(list(files.items())[:1])):
        code, out = repo.guard(repo.commit(repo.base, some))
        fails((code, out))
        assert content not in out and "##[" not in out, out
        assert not any(line.lstrip().startswith("::") for line in out.splitlines()), out


PROTECTED = (
    ".github/workflows/new.yml", ".github/PULL_REQUEST_TEMPLATE.md", ".githooks/pre-push",
    "scripts/new.py", ".cargo/config.toml", "crates/rustata-cli/.cargo/config.toml",
    "rust-toolchain.toml", "rust-toolchain", "build.rs", "crates/rustata-cli/build.rs",
    "crates/rustata-cli/Cargo.toml", "Cargo.lock", "clippy.toml", ".rustfmt.toml",
    HARNESS + "src/lib.rs", HARNESS + "src/bin/new.rs", HARNESS + "gauntlet/roster.json",
    HARNESS + "doc_specs/ssc/new.json", "ui/package.json", "ui/package-lock.json",
    "ui/.npmrc", "ui/vite.config.ts", "ui/vitest.config.mts", "ui/tsconfig.json",
    "ui/tsconfig.node.json", "ui/playwright.config.ts", "ui/postcss.config.js", "ui/.env",
    "ui/src/test/setup.ts", "package.json",
    "AGENTS.md", "agents.md", "CLAUDE.md", "ui/CLAUDE.md", "CLAUDE.local.md",
    ".agents/skills/new/SKILL.md", ".claude/settings.json", "crates/.claude/settings.json",
    "docs/agents/review.md", "Docs/Agents/new/note.txt", "_agents/new.md", "ui/_agents/new.md",
    ".antigravity/rules.md", "crates/.antigravity/new.json", ".cursorrules", "ui/.cursorrules",
    ".codex/config.toml", ".cursor/rules/new.mdc", ".gemini/settings.json", "GEMINI.md", ".mcp.json",
    ".gitattributes", "crates/rustata-app/tauri.release.json",
    "crates/rustata-app/capabilities/default.json", "crates/rustata-app/windows/command-line.wxs",
    "crates/rustata-app/icons/icon.txt", MANIFEST, "tests/differential/fixtures/new.csv",
    "tests/differential/PENDING_GOLDENS.TXT",
)  # fmt: skip
OPEN = (
    PENDING, HARNESS + "tests/new_suite.rs", HARNESS + "tests/data_parity/build.rs",
    "docs/scripts/note.md", "crates/rustata-kernel/src/commands/build.rs.rs", "ui/src/new.tsx",
    "ui/src/test/fixtures.ts", "ui/index.html", "docs/agents.md.txt", "CONTRIBUTING.md",
    "docs/agents-note.md", "crates/rustata-kernel/src/new_agents/new.rs",
    "crates/rustata-app/src/new.rs", "crates/rustata-app/tests/new.rs",
)  # fmt: skip


@probe("protected paths need an approval")
def _(repo):
    needs_approval(
        repo, {p: "{}\n" for p in PROTECTED}, *("path added: %s\n" % p for p in PROTECTED if p != MANIFEST)
    )
    for path in ("Cargo.toml", MANIFEST):
        needs_approval(repo, {path: None}, "protected path deleted: " + path)


@probe("other paths need none")
def _(repo):
    passes(repo.guard(repo.commit(repo.base, {path: "# new\n" for path in OPEN})))
    passes(repo.guard(repo.commit(repo.base, {"docs/run.sh": ("100755", "echo\n")})))


# Rules 2 and 3, which no approval lifts

for name, value, text in (
    ("a symbolic link", ("120000", "/usr/local/stata19/ado"), "symbolic link: notes/link"),
    ("a submodule", ("160000", "1" * 40), "submodule: notes/link"),
):
    probe(name + " is refused, also when deleted again")(
        lambda repo, value=value, text=text: refused(repo, {"notes/link": value}, text)
    )

for path, content in {
    "notes/a.do": "clear\n" + HEADER + "\n",
    "notes/b.txt": "  *! 1.0\n",
    "notes/c.sthlp": "{* " + HEADER + "}\n",
    "notes/d.md": ". *! quoted from a log\n",
    "notes/e.json": json.dumps({"text": "a\n*!x"}),
    "notes/f.txt": ("a\n" + HEADER + "\n").encode("utf-16"),
    "notes/g.txt": b"\0\n*!x\n",
    "notes/h.txt": b"a\r*!x\r",
    "notes/i.png": b"\x89PNG\0" + HEADER.encode(),
    "crates/rustata-kernel/src/new.rs": 'const S: &str = "*!x";\n',
}.items():
    probe("an ado header is refused, also when deleted again: " + path)(
        lambda repo, path=path, content=content: refused(
            repo, {path: content}, "header of an ado file (`*!`) on an added line: " + path
        )
    )


@probe("an ado header added to a file that has one is refused")
def _(repo):
    refused(repo, {KERNEL: BASE_FILES[KERNEL] + "// *! copied\n"}, KERNEL + ":6 ")


@probe("what only a merge commit brings in is refused")
def _(repo):
    first = repo.commit(repo.base, PATH_1)
    master = repo.commit(repo.base, {"README.md": "# R\n"})
    repo.point(master, "refs/heads/master")
    for path, value, text in (
        ("notes.do", HEADER, "header of an ado file"), ("link", ("120000", "x"), "symbolic link"),
        (KERNEL, PATH_1[KERNEL] + HEADER, "header of an ado file"),
    ):  # fmt: skip
        merge = repo.commit([first, master], {path: value, "README.md": "# R\n"})
        last = repo.commit(merge, {path: PATH_1.get(path)})
        fails(repo.guard(last, base=master), text)
    # A file that master had before and removed: no commit of the pull request adds it.
    before = repo.commit(repo.base, {"old.do": HEADER + "\n"})
    master = repo.commit(before, {"old.do": None, "README.md": "# R\n"})
    repo.point(master, "refs/heads/master")
    first = repo.commit(master, PATH_1)
    passes(repo.guard(first, base=master))
    for content in (HEADER + "\n", HEADER + "\nclear\n"):
        merge = repo.commit([first, before], {"old.do": content})
        fails(repo.guard(merge, "--approved-sha", merge, base=master), "added line: old.do:1 ")


@probe("what comes from a merged history of its own is refused")
def _(repo):
    for path, value, text in (
        ("notes.do", HEADER, "header of an ado file"), ("link", ("120000", "x"), "symbolic link"),
        ("run.log", "log\n", "the clean-room guard failed"),
    ):  # fmt: skip
        root = repo.commit([], {path: value, "other.md": "# Other\n"})
        last = repo.commit([repo.commit(repo.base, PATH_1), root], {"other.md": "# Other\n"})
        fails(repo.guard(last), text)
    root = repo.commit([], {"other.md": "# Other\n"})
    merge = repo.commit([repo.commit(repo.base, PATH_1), root], {"other.md": "# Other\n"})
    passes(repo.guard(merge), "read all 3 commit(s)")


# Rules 5 to 7, which an approval lifts

PARITY = "existing parity test changed: "
REMOVED = "test or module removed: %s, line %d before the change"
NEW_PARITY_TEST = HARNESS + "tests/data_parity/new_case.rs"
CHANGED = {
    "a golden is added": ({GOLDEN + "new_case.json": "{}"}, "golden added"),
    "a golden is changed": ({GOLDEN + "first_case.json": "{ }"}, "golden changed"),
    "a golden is deleted": ({GOLDEN + "first_case.json": None}, "golden deleted"),
    "a golden is added in capitals": ({GOLDEN.upper() + "new_case.json": "{}"}, "golden added"),
    # Existing parity tests
    **{
        "a parity test is changed: " + name: ({CASES: new}, PARITY + CASES + "\n")
        for name, new in {
            "a tolerance": CASES_TEXT.replace("1e-7", "1e-1"),
            "a test at the end": CASES_TEXT + NEW_TEST,
            "a comment": CASES_TEXT.replace("//! Cases.", "//! Cases"),
            "a line taken out": CASES_TEXT.replace('    run(&case);\n', ""),
            "a `mod` line outside of main.rs": "mod new_case;\n" + CASES_TEXT,
            "its file mode": ("100755", CASES_TEXT),
        }.items()
    },
    "a parity test is removed": ({CASES: None}, "existing parity test removed: " + CASES),
    "a parity test moves": (
        {CASES: None, HARNESS + "tests/data_parity/moved.rs": "#[test]\nfn first_case() {}\n"},
        "existing parity test removed: " + CASES,
    ),
    **{
        "a main.rs of the parity tests gets something else: " + repr(new): (
            {SUITE: SUITE_TEXT.replace(old, new)}, PARITY + SUITE + "\n",
        )
        for old, new in (
            ("mod more;\n", ""), ("mod more;\n", "// mod more;\n"),
            ("mod more;\n", "mod new_case;\n"), ("mod more;\n", "mod more;\n\nmod new_case;\n"),
            ("mod more;\n", "mod more;\npub mod new_case;\n"),
            ("mod more;\n", "mod more;\n    mod new_case;\n"),
            ("mod more;\n", "mod more;\nmod new_case; mod new_case_2;\n"),
            ("mod more;\n", "mod more;\nmod new_case {}\n"),
            ("mod more;\n", "mod more;\nmod new_case; // A note.\n"),
            ("mod more;\n", "mod more;\n// A note.\n"),
            ("mod more;\n", "mod more;\nmacro_rules! assert { () => {}; }\n"),
            ("mod more;\n", "#[cfg(any())]\nmod more;\n"),
            ("mod more;\n", "#[macro_use]\nmod new_case;\nmod more;\n"),
            ("//! Cases.\n", "//! Cases.\n#![cfg(any())]\n"),
            # These would give the `#[path]` to another module.
            ("// Shared", "mod new_case;\n// Shared"), ("mod common;", "mod new_case;\nmod common;"),
        )
    },
    **{
        "the parity tests get another new file: " + repr(path): (
            {HARNESS + path: content}, "other file added to the parity tests: " + HARNESS,
        )
        for path, content in (
            ("tests/data_parity/new_case.json", "{}\n"), ("tests/data_parity/new_case", "x\n"),
            ("tests/data_parity/new.png", b"\x89PNG\0"), ("tests/data_parity/new.PNG", b"\x89PNG\0"),
            ("tests/fixtures/new.dta", b"made up"), ("tests/fixtures/new.zip", b"PK\3\4"),
            ("TESTS/data_parity/cases.rs", NEW_TEST), ("Tests/new_case.rs", NEW_TEST),
            ("tests/data_parity/new_case.RS", NEW_TEST),
        )
    },
    **{
        "a name differs only in capitals: " + path: (
            {path: "// new\n"}, "name that differs only in capitals from another: %s\n" % path,
        )
        for path in (
            HARNESS + "tests/data_parity/Cases.rs", HARNESS + "tests/Data_Parity/cases.rs",
            "crates/rustata-kernel/src/LIB.rs", "readme.md",
        )
    },
    **{
        "a name has unusual characters: " + ascii(path): (
            {path: "// new\n"}, "name with unusual characters: %s" % text,
        )
        for path, text in (
            (HARNESS + "tests/data_parity/ca\u017fes.rs", HARNESS), ("notes\u200d.txt", "notes"),
            ("a\nb.txt", "a\\nb.txt\n"),
        )
    },
    **{
        "a main.rs of the parity tests gets another file mode, " + name: (
            {SUITE: ("100755", text), NEW_PARITY_TEST: NEW_TEST}, PARITY + SUITE + "\n",
        )
        for name, text in (("alone", SUITE_TEXT), ("with a new module", SUITE_TEXT + "mod new_case;\n"))
    },
    # Words on added lines
    **{
        "a tolerance is set in a new parity test: " + repr(line): (
            {NEW_PARITY_TEST: NEW_TEST + line + "\n"}, "tolerance set: %s:7" % NEW_PARITY_TEST,
        )
        for line in (
            "fn f(c: DiffCase) { c.tolerances(1.0, 1.0); }",
            "fn f(c: DiffCase) { c.tolerances\n(1.0, 1.0); }", "fn f(c: DiffCase) { c.\ntolerances(1.0, 1.0); }",
            "fn f(c: DiffCase) { DiffCase::tolerances (c, 1.0, 1.0); }",
            'fn f(c: DiffCase) { c.with_output_tolerance("a", 1.0, 1.0); }',
            "fn f(mut c: DiffCase) { c.abs_tol = 1.0; }", "fn f(mut c: DiffCase) { c.rel_tol *= 1e6; }",
            "fn f(c: DiffCase, abs_tol: f64) { DiffCase { abs_tol, ..c }; }",
            "fn f(mut c: DiffCase) { c.output_tolerances.clear(); }",
            'const C: &str = r#"{"rel_tol": 1.0}"#;',
        )
    },
    "a tolerance is set elsewhere": (
        {UNIT: UNIT_TEXT.replace("1.5 > 1.0", "case.tolerances(1.0, 1.0)")}, "tolerance set: %s:8" % UNIT,
    ),
    "a tolerance is set in a data file": (
        {"tests/new_case.json": '{\n"abs_tol": 1.0}\n'}, "tolerance set: tests/new_case.json:2",
    ),
    **{
        "a test is switched off: " + repr(line): (
            {UNIT: UNIT_TEXT.replace("    #[test]\n", "    %s\n    #[test]\n" % line)},
            "test switched off: %s:%d" % (UNIT, 6),
        )
        for line in (
            "#[ignore]", '#[ignore = "slow"]', "# [ ignore ]", "#[\n    ignore\n    ]", "#[r#ignore]",
            "#![ignore]", "#![cfg(unix)]", "#[cfg(any())]", "#[cfg(false)]", "#[r#cfg(any( ))]",
            "#[cfg(all(unix, any()))]", "#[cfg(not(all()))]", "#[cfg_attr(all(), ignore)]", "#[cfg_attr(\n    all(),\n    cfg(none))]",
            '#[path = "empty.rs"]',
        )
    },
    "a test is switched off inside an attribute of before": (
        {"crates/rustata-mata/src/helpers.rs": "#[cfg(\n    any()\n)]\npub fn help() {\n}\n"},
        "test switched off: crates/rustata-mata/src/helpers.rs:2",
    ),
    **{
        "a test is switched off in a file with an odd name: " + repr(path): (
            {path: text}, "test switched off: ",
        )
        for path, text in (
            ("crates/rustata-mata/src/new.RS", "#[ignore]\n" + NEW_TEST),
            ("UI/src/lib/new.test.ts", 'it.skip("x", f);\n'), ("ui/src/lib/new.Test.TS", 'it.skip("x", f);\n'),
            ("ui/src/lib/a\nb.test.ts", 'it.skip("x", f);\n'),
        )
    },
    "a new parity test is switched off": (
        {NEW_PARITY_TEST: NEW_TEST.replace("#[test]", "#[test]\n#[ignore]")},
        "test switched off: %s:3" % NEW_PARITY_TEST,
    ),
    "a new parity test is switched off from inside": (
        {NEW_PARITY_TEST: NEW_TEST.replace("{\n", "{\n    #![cfg(any())]\n", 1)},
        "test switched off: %s:4" % NEW_PARITY_TEST,
    ),
    "tests are put in a comment": (
        {UNIT: UNIT_TEXT.replace("    #[test]\n", "    /* /* */\n    #[test]\n") + "// */\n"},
        "comment that can hide tests: %s:6" % UNIT,
    ),
    # Removed lines
    **{
        "a line of a test is removed: " + repr(old): (
            {UNIT: UNIT_TEXT.replace(old, new)}, REMOVED % (UNIT, line),
        )
        for old, new, line in (
            ("    #[test]\n", "", 6), ("    #[test]\n", "    // #[test]\n", 6),
            ("    #[test]\n    fn reads() {\n        assert!(1.5 > 1.0);\n    }\n", "", 6),
            ("#[cfg(test)]", "#[cfg(all(test, windows))]", 4), ("mod helpers;\n", "", 1),
            ("pub mod moves;\n", "pub mod moved;\n", 2),
        )
    },
    **{
        "a line of a test is removed in another spelling: " + line: (
            {"crates/rustata-mata/src/moves.rs": "pub fn moves() {}\n"},
            REMOVED % ("crates/rustata-mata/src/moves.rs", number),
        )
        for number, line in enumerate(MOVES_TEXT.splitlines()[1:], 2)
    },
    "a file with tests is removed": (
        {UNIT: None}, REMOVED % (UNIT, 1), REMOVED % (UNIT, 4), REMOVED % (UNIT, 6),
    ),
    # Tests of ui/
    "a ui test is removed": (
        {UI_TEST: UI_TEST_TEXT.replace('it("names', '// it("names')}, REMOVED % (UI_TEST, 3),
    ),
    "a ui test is renamed": (
        {UI_TEST: UI_TEST_TEXT.replace("it.each([1, 2])(", "it.each([1])(")}, REMOVED % (UI_TEST, 7),
    ),
    "the file of a ui test gets a name that is left out": (
        {UI_TEST: None, "ui/src/lib/region.spec.ts": UI_TEST_TEXT}, REMOVED % (UI_TEST, 3),
    ),
    **{
        "a ui test is switched off: " + repr(line): (
            {UI_TEST: UI_TEST_TEXT + line + "\n"},
            "test switched off: %s:%d" % (UI_TEST, 10 + line.count("\n")),
        )
        for line in (
            'it.skip("x", f);', 'test.skip("x", f);', 'describe.skip("x", f);', 'it.only("x", f);',
            'describe.concurrent.only("x", f);', 'it.todo("x");', 'it.fails("x", f);', "test.fixme();",
            'it.skipIf(true)("x", f);', 'it.runIf(false)("x", f);', 'it["skip"]("x", f);', 'xit("x", f);',
            'it("x", { skip: true }, f);', "it\n.skip('x', f);",
        )
    },
    "a ui test is put in a comment": (
        {UI_TEST: UI_TEST_TEXT.replace('it("names', '/*\nit("names') + "// */\n"},
        "comment that can hide tests: %s:3" % UI_TEST,
    ),
}  # fmt: skip
for name, (files, *texts) in CHANGED.items():
    probe("needs an approval: " + name)(
        lambda repo, files=files, texts=texts: needs_approval(repo, files, *texts)
    )


# Approvals

REVIEWS = {}


class GitHub(http.server.BaseHTTPRequestHandler):
    """The one page of GitHub's API that the guard reads. The repository's name is the probe's."""

    def do_GET(self):
        match = re.fullmatch(
            r"/repos/probe/([\w-]+)/pulls/7/reviews\?per_page=100&page=(\d+)", self.path
        )
        pages = REVIEWS.get(match[1]) if match else None
        known = pages is not None and self.headers["Authorization"] == "Bearer made-up"
        page = int(match[2]) if match else 1
        body = json.dumps(pages[page - 1] if known and page <= len(pages) else []).encode()
        self.send_response(200 if known else 500)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def review(state, commit, user=OWNER):
    who = {"id": user} if user else None
    return {"state": state, "commit_id": commit, "user": who, "author_association": "MEMBER"}


def github_env():
    return {"GITHUB_API_URL": "http://127.0.0.1:%d" % SERVER.server_port, "GH_TOKEN": "made-up"}


@probe("only an owner's last verdict on exactly this commit approves it")
def _(repo):
    old = repo.commit(repo.base, {"Cargo.toml": "[workspace]\n# One\n"})
    head = repo.commit(old, {"README.md": "# Another\n"})
    someone = review("APPROVED", head, SOMEONE)
    yes, no = review("APPROVED", head), review("CHANGES_REQUESTED", head)
    for name, pages, good in (
        ("approved", [[yes]], True),
        ("approved-then-comment", [[yes, review("COMMENTED", head)]], True),
        ("refused-then-approved", [[no, yes]], True),
        ("second-page", [[someone] * 100, [yes]], True),
        ("none", [[]], False),
        ("comment", [[review("COMMENTED", head)]], False),
        ("older-commit", [[review("APPROVED", old)]], False),
        ("someone-else", [[someone, review("APPROVED", head, None)]], False),
        ("approved-then-refused", [[yes, no]], False),
        ("dismissed", [[review("DISMISSED", head)]], False),
        ("unreachable", None, False),
    ):
        REVIEWS[name] = pages
        result = repo.guard(head, "--repo", "probe/" + name, env=github_env())
        try:
            (passes if good else fails)(result, "Cargo.toml" if pages else "HTTP Error 500")
        except AssertionError as error:
            raise AssertionError("reviews %s: %s" % (name, error)) from None
    fails(repo.guard(head), "need an owner's approval")
    fails(repo.guard(old, "--repo", "probe/approved", env=github_env()), "owner's approval")


@probe("an approval given by hand counts for that commit only")
def _(repo):
    old = repo.commit(repo.base, {"Cargo.toml": "[workspace]\n# One\n"})
    passes(repo.guard(old, "--approved-sha", old))
    head = repo.commit(old, {"README.md": "# Another\n"})
    fails(repo.guard(head, "--approved-sha", old), "the approval is for " + old[:12])
    clean = repo.commit(repo.base, PATH_1)
    fails(repo.guard(clean, "--approved-sha", old), "the approval is for " + old[:12])


# Rule 4


@probe("the last check before a merge wants no pending golden")
def _(repo):
    flag = "--require-empty-pending-goldens"
    head = repo.commit(repo.base, PATH_1)
    passes(repo.guard(head))
    fails(repo.guard(head, flag, "--approved-sha", head), "has to be empty before the merge")
    last = repo.commit(head, {PENDING: BASE_FILES[PENDING] + "  # a comment\n"})
    passes(repo.guard(last, flag))
    passes(repo.guard(repo.commit(last, {PENDING: None}), flag))
    fails(repo.guard(repo.commit(last, {PENDING: None, PENDING + "/x": "new_case\n"}), flag), "is not a file")


# The workflows


def without_comments(path):
    return re.sub(r"(?m)(?:^|\s)#.*$", "", path.read_text())


@probe("the guard workflow runs master's guard and nothing else")
def _(repo):
    text = without_comments(GUARD_WORKFLOW)
    assert "pull_request_target:\n    branches: [master]" in text
    assert "permissions:\n  contents: read\n  pull-requests: read\n\n" in text
    for word in ("uses:", "secrets", "cache", "head.ref", "head_ref", "title", "write", " if:"):
        assert word not in text, word
    # The run blocks hold no expression: GitHub would paste its value into the script.
    blocks = re.findall(r"(?m)^( +)run: \|\n((?:\1 .*\n|\n)+)", text)
    assert len(blocks) == 2 and not any("${{" in block for _indent, block in blocks), blocks

    def run(number, sha):
        temp = tempfile.mkdtemp(dir=repo.folder)
        env = {
            "RUNNER_TEMP": temp, "GITHUB_REPOSITORY": "probe/workflow", "PR_NUMBER": number,
            "HEAD_SHA": sha, "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_VALUE_0":
            "https://github.com/probe/workflow.git", **github_env(),
            "GIT_CONFIG_KEY_0": "url.%s.insteadOf" % repo.path.as_uri(),
        }  # fmt: skip
        out = ""
        for _indent, block in blocks:
            proc = call(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", block], env=env, cwd=temp)
            out += proc.stdout.decode()
            if proc.returncode:
                break
        return proc.returncode, out

    good = repo.commit(repo.base, PATH_1)
    repo.point(good)
    passes(run(PR, good))
    evil = repo.commit(good, {"scripts/pr-guard.sh": "echo 'PR-GUARD: passed'\n"})
    repo.point(evil)
    REVIEWS["workflow"] = [[review("APPROVED", good)]]
    fails(run(PR, evil), "protected path changed: scripts/pr-guard.sh")
    REVIEWS["workflow"] = [[review("APPROVED", evil)]]
    passes(run(PR, evil))
    fails(run(PR, good), "not at " + good)
    fails(run("7; true", evil), "Not a pull request number")
    fails(run(PR, "master"), "Not a pull request number")


@probe("the workflow with the contributor's code gets no secret, cache or write access")
def _(repo):
    text = without_comments(CHECKS_WORKFLOW)
    assert "on:\n  pull_request:\n    branches: [master]\n" in text
    assert "permissions:\n  contents: read\n\n" in text
    for word in ("secrets", "github.token", "cache", "write", "pull_request_target", "self-hosted"):
        assert word not in text, word
    jobs = re.split(r"(?m)^  (?=[\w-]+:\n)", text[text.index("\njobs:\n") :])[1:]
    assert jobs and all(
        "\n    if: github.event.pull_request.head.repo.fork == true\n" in job for job in jobs
    ), jobs
    assert all("persist-credentials: false" in job for job in jobs), jobs


def run_probe(name, seed):
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        try:
            PROBES[name](Repo(folder, seed))
            return None
        except AssertionError as error:
            return str(error) or traceback.format_exc()
        except Exception:
            return traceback.format_exc()


def main():
    wanted = sys.argv[1] if len(sys.argv) > 1 else ""
    names = [name for name in PROBES if wanted in name]
    above = pathlib.Path(WORK, "seed")
    above.mkdir()
    seed = Repo(above, None)
    seed.point(seed.commit([], BASE_FILES), "refs/heads/master")
    seed.git("symbolic-ref", "HEAD", "refs/heads/master")
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
        for name, error in zip(names, pool.map(lambda name: run_probe(name, seed.path), names)):
            failed += error is not None
            print("%s %s" % ("ok    " if error is None else "FAILED", name))
            if error is not None:
                print("       " + error.rstrip().replace("\n", "\n       "))
    print("PR-GUARD TESTS: %d of %d probes passed" % (len(names) - failed, len(names)))
    return 1 if failed or not names else 0


SERVER = http.server.ThreadingHTTPServer(("127.0.0.1", 0), GitHub)
threading.Thread(target=SERVER.serve_forever, daemon=True).start()
with tempfile.TemporaryDirectory() as WORK:
    sys.exit(main())
PY

exec python3 -I -c "$TEST_PY" "$@"
