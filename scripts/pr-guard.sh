#!/usr/bin/env bash
# Guard for pull requests from outside: reads the commits of one pull request and never runs or
# checks out a file of it. .github/workflows/external-pr-guard.yml runs the copy on `master`, so a
# pull request can't change the rules that it is checked by.
#
# Usage, in a repository (bare is enough) that holds the full history of `master` and the ref
# refs/pull/<number>/head:
#
#   scripts/pr-guard.sh --base <commit of master> --head <commit> --pr <number>
#                       [--repo <owner/name>] [--approved-sha <commit>]
#                       [--require-empty-pending-goldens]
#
#   --base, --head       full commit ids. refs/pull/<number>/head has to be at --head.
#   --repo               look for an owner's approving review on GitHub, when something needs one.
#                        GH_TOKEN or GITHUB_TOKEN is used if set; reading reviews is all it needs.
#   --approved-sha       the commit an owner approved, if the caller already knows. It has to be
#                        --head: an approval of any other commit fails the guard.
#   --require-empty-pending-goldens
#                        for the last check before a merge: every golden has been recorded.
#
# These always fail:
#   1. whatever the clean-room guard of --base (scripts/pre-push-guard.sh) finds in any commit of
#      <base>..<head> or in the files at <head>. It also has to report exactly as many commits as
#      git counts there, and more than none, so a shallow fetch or lost input can't pass;
#   2. a symbolic link, a submodule or an unusual file mode, in any commit;
#   3. a line added in any commit with the header of an ado file (`*!`). Only added lines count:
#      some files on `master` contain such lines of our own;
#   4. with --require-empty-pending-goldens, an entry in tests/differential/pending_goldens.txt.
#
# These fail until an owner approves exactly <head> in a review. One more commit needs a new one:
#   5. a golden added, changed or deleted;
#   6. any change in crates/rustata-stata-test/tests except what adds a test: a new .rs file, and a
#      plain line `mod name;` in a main.rs. Also a line added anywhere that sets a tolerance;
#   7. a line with a test or a `mod name;` removed, or one added that switches a test off;
#   8. a change to a protected path: what builds, tests and checks Rustata, and what instructs the
#      coding agents that work on it (see PROTECTED below). Also a file that a Mac or Windows could
#      take for another one: its name differs only in capitals, or isn't plain ASCII.
#
# Rules 5 to 8 compare <head> with the commit where the pull request left `master`, as GitHub does.
# Rules 6 and 7 look for words in added and removed lines. On purpose they don't parse Rust: this is
# a first check that always gives the same answer, not a judge of what a test is worth. Outside of
# the parity tests it doesn't see a test that is rewritten to check less, or hidden by a macro or an
# odd spelling. That is for the owner's review, without which nothing from outside is merged.
# What a commit contains is never printed, only where it is.
set -euo pipefail

if ! command -v python3 >/dev/null 2>&1; then
  echo "PR-GUARD: python3 is required" >&2
  exit 1
fi

read -r -d '' GUARD_PY <<'PY' || true
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request

# The people whose approval counts, by GitHub user id. A login can be given up and taken by someone
# else, and for the owner of an organization GitHub reports no more than "MEMBER".
OWNER_IDS = frozenset({16311215})

GOLDEN_DIR = "tests/differential/golden/"
PENDING_GOLDENS = "tests/differential/pending_goldens.txt"
# Never protected: where a new test goes.
OPEN_PATHS = re.compile(
    r"tests/differential/pending_goldens\.txt|crates/rustata-stata-test/tests/.*\.rs"
)
# Matched against the lower-case path, so `agents.md` counts on every file system.
PROTECTED = re.compile(
    r"""
    (?:\.github|\.githooks|scripts)/.*
    | crates/rustata-stata-test/(?!tests/).*        # the harness and the data it is built with
    | tests/replication_bundles/.*                  # lists files the clean-room guard rejects
    | tests/differential/(?!golden/).*              # data that the parity tests read
    | crates/rustata-app/(?!src/|tests/).*          # what goes into the installers, and how
    | ui/(?!index\.html\Z)[^/]*                     # package, build and test settings
    | ui/src/test/setup\.ts                         # runs before every test of ui/
    | docs/agents/.*
    | (?:.*/)?(?:
        \.cargo/.* | rust-toolchain(?:\.toml)? | build\.rs | cargo\.(?:toml|lock)
      | \.?(?:rustfmt|clippy)\.toml
      | package\.json | package-lock\.json | npm-shrinkwrap\.json | \.npmrc
      | tsconfig[^/]*\.json | (?:vite|vitest|playwright)\.config\.[^/]*
      | \.gitattributes | \.gitmodules              # change what git and GitHub show of a file
      | (?:\.(?:agents|antigravity|claude|codex|cursor|gemini)|_agents)/.*
      | (?:agents|claude|gemini)(?:\.[^/]*)?\.md | \.mcp\.json | \.cursorrules
    )
    """,
    re.X | re.S,
)

ORDINARY_MODES = {"100644", "100755"}
MODE_NAMES = {"120000": "symbolic link", "160000": "submodule"}

# `*!` at the start of a line, of a quoted text or after a log's prompt, also as `\n*!` inside a
# string. Not `**bold**!`, `/*! a licence */` or `(a*b)*!c`.
ADO_HEADER = re.compile(rb"(?<![\w*/.,;:)\]}!?])\*!|\\[nrt]\*!|\*![ \t]*version\b", re.I)
# In an image or a font the two bytes also occur by chance, so there some text has to follow.
ADO_HEADER_IN_BINARY = re.compile(rb"\*![ \t]*[\x20-\x7e]{6}")
BINARY_SUFFIXES = (
    ".dta", ".gif", ".gz", ".icns", ".ico", ".jpeg", ".jpg", ".ods", ".pdf", ".png", ".ttf",
    ".wasm", ".webp", ".woff", ".woff2", ".xls", ".xlsx", ".zip",
)  # fmt: skip

# The tests that compare Rustata with Stata, and the one line that may be added to a file there.
PARITY_TESTS = "crates/rustata-stata-test/tests/"
NEW_MODULE = re.compile(r"mod [A-Za-z_]\w*;")
TOLERANCE = re.compile(
    r"(?:\.|::)\s*tolerances\b|\b(?:with_)?output_tolerances?\b|\b(?:abs|rel)_tol\b"
)
# `#[ignore]`, `#[path = ".."]`, `#![cfg(..)]`, a `cfg` with `any()`, `all()` or `false` in it, and
# a `cfg_attr` with one of them. The compiler reads `r#cfg` like `cfg`.
SWITCHED_OFF = re.compile(
    r"#\s*!?\s*\[\s*(?:r#)?(?:ignore|path)\b|#\s*!\s*\[\s*(?:r#)?cfg\b"
    r"|#\s*\[\s*(?:r#)?cfg\s*\([^\]]*(?:\b(?:any|all)\s*\(\s*\)|\bfalse\b)"
    r"|#\s*!?\s*\[\s*(?:r#)?cfg_attr\b[^\]]*\b(?:ignore|path|cfg)\b"
)
# `#[test]`, `#[cfg(test)]` and `mod name;`.
TEST_LINE = re.compile(
    r"#\s*\[\s*(?:r#)?(?:\w+\s*::\s*)*test\b|#\s*!?\s*\[\s*(?:r#)?cfg\b.*\btest\b"
    r"|^\s*(?:pub\b\s*(?:\([^)]*\))?\s*)?mod\s+(?:r#)?\w+\s*;"
)
UI_TESTS = re.compile(r"ui/.*\.(?:test|spec)\.[cm]?[jt]sx?", re.I | re.S)
UI_TEST_LINE = re.compile(r"\s*(?:it|test|describe|suite)\b(?:\.\w+)*\s*\(")
UI_SWITCHED_OFF = re.compile(
    r"""\.(?:skip|only|todo|fails|fixme|skipIf|runIf)\b|\w\[["'](?:skip|only|todo|fails)["']"""
    r"""|\b(?:xit|xtest|xdescribe|fdescribe)\b|\bskip\s*:"""
)
HUNK = re.compile(rb"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class Stop(Exception):
    """The pull request can't be checked, which fails it."""


def shown(text):
    """Text from a pull request, fit for a public log: on one line, and no command to the runner."""
    text = text.encode("utf-8", "surrogateescape").decode("utf-8", "backslashreplace")
    text = "".join(c if c.isprintable() else c.encode("unicode_escape").decode() for c in text)
    return text[:300].replace("##[", "# #[")


def git(*args, data=None):
    proc = subprocess.run(["git", *args], input=data, capture_output=True)
    if proc.returncode != 0:
        raise Stop("git %s failed: %s" % (args[0], proc.stderr.decode("utf-8", "replace").strip()))
    return proc.stdout


def commit_id(rev):
    """The full id of a commit, or None. Never fetches anything."""
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "--end-of-options", rev + "^{commit}"],
        capture_output=True,
    )
    return proc.stdout.decode().strip() if proc.returncode == 0 else None


def tree_entries(rev, *paths):
    """path -> (mode, object id) of every file in a commit."""
    out = {}
    for entry in git("ls-tree", "-r", "-z", "--full-tree", rev, "--", *paths).split(b"\0"):
        if entry:
            meta, path = entry.split(b"\t", 1)
            mode, _kind, oid = meta.decode().split()
            out[path.decode("utf-8", "surrogateescape")] = (mode, oid)
    return out


def changes(old, new):
    """path -> (old id or None, new mode, new id or None) of every file that differs."""
    raw = git("diff-tree", "-r", "-z", "--no-renames", "--no-commit-id", old, new).split(b"\0")
    out = {}
    for meta, path in zip(raw[::2], raw[1::2]):
        old_mode, mode, old_oid, oid, _status = meta.decode().lstrip(":").split()
        out[path.decode("utf-8", "surrogateescape")] = (
            None if set(old_mode) == {"0"} else old_oid,
            mode,
            None if set(mode) == {"0"} else oid,
        )
    return out


def read_blobs(oids):
    """Content of every blob. One that is missing stops the guard."""
    oids = sorted(set(oids))
    data = git("cat-file", "--batch", data="".join(oid + "\n" for oid in oids).encode())
    out, pos = {}, 0
    for oid in oids:
        end = data.index(b"\n", pos)
        header = data[pos:end].decode().split()
        if len(header) != 3 or header[:2] != [oid, "blob"]:
            raise Stop("object %s is missing here: fetch the full history" % oid)
        pos = end + 1 + int(header[2]) + 1
        out[oid] = data[end + 1 : pos - 1]
    return out


def require_blobs(oids):
    """The clean-room guard passes over a blob that it can't read, so all have to be here."""
    asked = "".join(oid + "\n" for oid in sorted(set(oids))).encode()
    for line in git("cat-file", "--batch-check", data=asked).decode().splitlines():
        if line.split()[1:2] != ["blob"]:
            raise Stop("object %s is missing here: fetch the full history" % line.split()[0])


def hunks(old_oid, new_oid):
    """(first line, number of lines) before and after, for every change between two blobs."""
    diff = git(
        "diff", "--no-ext-diff", "--no-textconv", "--no-color", "--text", "--unified=0",
        "--inter-hunk-context=0", old_oid, new_oid,
    )  # fmt: skip
    # Without context, every other line starts with `+`, `-`, `\` or a word.
    found = (HUNK.match(line) for line in diff.split(b"\n"))
    return [[int(n) if n else 1 for n in hunk.groups()] for hunk in found if hunk]


def added_lines(old_oid, new_oid, blob):
    """Numbers of the lines of `blob` that start with `+` in its diff."""
    if old_oid is None:
        return set(range(1, blob.count(b"\n") + 2))
    return {
        line
        for _old, _count, first, count in hunks(old_oid, new_oid)
        for line in range(first, first + count)
    }


def changed_lines(old_oid, new_oid, blobs):
    """(removed, added), each as line number -> text. Without one of the blobs, all of the other."""
    spans = hunks(old_oid, new_oid) if old_oid and new_oid else [[1, sys.maxsize, 1, sys.maxsize]]
    out = []
    for oid, at in ((old_oid, 0), (new_oid, 2)):
        lines = blobs[oid].decode("utf-8", "replace").split("\n") if oid else []
        out.append(
            {
                number: lines[number - 1]
                for span in spans
                for number in range(span[at], min(span[at] + span[at + 1], len(lines) + 1))
            }
        )
    return out


def clean_room_problems(base, head, pr, count):
    """Rule 1: runs the clean-room guard as it is at `base` and checks what it says it read."""
    guard = git("cat-file", "blob", base + ":scripts/pre-push-guard.sh")
    update = "refs/pull/%s/head %s refs/heads/master %s\n" % (pr, head, base)
    # It knows a pinned file by the lists in the commits that it reads. This line has it read the
    # files at `base` too, so a pull request can't take a file off the list and then add it.
    update += "refs/heads/master %s refs/heads/master %s\n" % (base, base)
    with tempfile.TemporaryDirectory() as folder:
        script = os.path.join(folder, "pre-push-guard.sh")
        with open(script, "wb") as file:
            file.write(guard)
        proc = subprocess.run(["bash", script], input=update.encode(), capture_output=True)
    if proc.returncode != 0:
        print("PR-GUARD: the clean-room guard of %s says:" % base[:12])
        for line in proc.stderr.decode("utf-8", "surrogateescape").splitlines()[:200]:
            print("  | " + shown(line))
        return ["the clean-room guard failed (see above)"]
    # Its standard output holds no text of the pull request.
    said = proc.stdout.decode("utf-8", "replace").splitlines()
    read = [
        (int(m[1]), int(m[2]))
        for m in (
            re.match(
                r"PRE-PUSH-GUARD: push to .*\(2 ref update\(s\).*\): "
                r"inspected (\d+) commit\(s\), (\d+) tip tree\(s\)",
                line,
            )
            for line in said
        )
        if m
    ]
    if read != [(count, 2)] or said[-1:] != ["PRE-PUSH-GUARD: passed"]:
        return [
            "the clean-room guard has to read %d commit(s) and the files of 2, but reports %s"
            % (count, " and ".join("%d and %d" % r for r in read) or "no pushed commit")
        ]
    print("PR-GUARD: the clean-room guard of %s read all %d commit(s)" % (base[:12], count))
    return []


def own_changes(commit, parents):
    """path -> (ids before, mode, id) of what a commit itself brings in: for a merge, only what
    differs from every parent. The rest of a merge comes from commits that are checked as well, or
    from `master`."""
    empty = git("hash-object", "-t", "tree", "--stdin", data=b"").decode().strip()
    per_parent = [changes(parent, commit) for parent in parents or [empty]]
    return {
        path: ([c[path][0] for c in per_parent], mode, oid)
        for path, (_old, mode, oid) in per_parent[0].items()
        if all(path in c for c in per_parent)
    }


def mode_problems(where, files):
    """Rule 2."""
    for path, (_old, mode, oid) in files.items():
        if oid is not None and mode not in ORDINARY_MODES:
            kind = MODE_NAMES.get(mode, "file with the mode " + mode)
            yield "%s: %s (%s)" % (kind, shown(path), where)


def header_problems(commit, files, blobs, on_master):
    """Rule 3."""
    for path, (olds, mode, oid) in files.items():
        if oid is None or mode not in ORDINARY_MODES or oid in on_master:
            continue
        binary = path.lower().endswith(BINARY_SUFFIXES)
        pattern = ADO_HEADER_IN_BINARY if binary else ADO_HEADER
        # Text in UTF-16 has a NUL beside every letter.
        lines = enumerate(blobs[oid].split(b"\n"), 1)
        hits = {n for n, line in lines if pattern.search(line.replace(b"\0", b""))}
        for old in olds if hits else ():
            hits &= added_lines(old, oid, blobs[oid])
        for line in sorted(hits):
            yield "header of an ado file (`*!`) on an added line: %s:%d (commit %s)" % (
                shown(path), line, commit[:12],
            )  # fmt: skip


def path_findings(files, after):
    """Rules 5 and 8. `after` has all files of the pull request's last commit."""
    names = collections.Counter(path.lower() for path in after)
    for path, (old, _mode, new) in files.items():
        if new and names[path.lower()] > 1:
            yield "name that differs only in capitals from another: %s" % shown(path)
        if new and not (path.isascii() and path.isprintable()):
            yield "name with unusual characters: %s" % shown(path)
        what = "added" if old is None else "deleted" if new is None else "changed"
        if path.lower().startswith(GOLDEN_DIR):
            yield "golden %s: %s" % (what, shown(path))
        elif PROTECTED.fullmatch(path.lower()) and not OPEN_PATHS.fullmatch(path):
            yield "protected path %s: %s" % (what, shown(path))


def only_adds_modules(path, removed, added, text):
    """Whether a main.rs of the parity tests only got new plain `mod name;` lines."""
    if not path.endswith("/main.rs") or removed:
        return False
    lines = text.split("\n")
    for number, line in added.items():
        above = number - 1
        while above and re.match(r"\s*(?://|$)", lines[above - 1]):
            above -= 1
        # Below an attribute the new line would take it from the next one.
        if not NEW_MODULE.fullmatch(line) or above and not lines[above - 1].endswith(";"):
            return False
    return True


def test_findings(files, before, blobs):
    """Rules 6 and 7. `before` has the files of the commit that `files` is compared with."""
    for path, (old, mode, new) in files.items():
        if mode == "160000":
            continue
        # As with the protected paths, no spelling in capitals gets around a rule.
        rust, ui = path.lower().endswith(".rs"), UI_TESTS.fullmatch(path)
        parity = path.lower().startswith(PARITY_TESTS)
        binary = path.lower().endswith(BINARY_SUFFIXES)
        removed, added = ({}, {}) if binary else changed_lines(old, new, blobs)
        text = blobs[new].decode("utf-8", "replace") if new and not binary else ""
        if parity and old is None:
            if not (path.startswith(PARITY_TESTS) and path.endswith(".rs")):
                yield "other file added to the parity tests: %s" % shown(path)
        elif parity and new is None:
            yield "existing parity test removed: %s" % shown(path)
        elif parity:
            if mode != before[path][0] or not only_adds_modules(path, removed, added, text):
                yield "existing parity test changed: %s" % shown(path)
        found = []
        if not path.endswith(".md"):
            found.append((TOLERANCE, "tolerance set"))
        if rust or ui:
            found.append((SWITCHED_OFF if rust else UI_SWITCHED_OFF, "test switched off"))
        for pattern, what in found:
            for match in pattern.finditer(text):
                first = text.count("\n", 0, match.start()) + 1
                lines = range(first, first + match[0].count("\n") + 1)
                line = next((number for number in lines if number in added), None)
                if line:
                    yield "%s: %s:%d" % (what, shown(path), line)
        if parity or not (rust or ui):
            continue
        for number, line in removed.items():
            if TEST_LINE.search(line) if rust else UI_TEST_LINE.match(line):
                what = "test or module removed: %s, line %d before the change"
                yield what % (shown(path), number)
        for number, line in added.items() if old else ():
            # The tests of ui/ have such comments in their texts.
            if line.count("/*") > line.count("*/") and (rust or line.lstrip().startswith("/*")):
                yield "comment that can hide tests: %s:%d" % (shown(path), number)


def pending_goldens(head):
    """Entries of the list, read the way the test harness reads it."""
    entry = tree_entries(head, PENDING_GOLDENS)
    if not entry:
        return []
    if list(entry) != [PENDING_GOLDENS]:
        raise Stop("%s is not a file" % PENDING_GOLDENS)
    _mode, oid = entry[PENDING_GOLDENS]
    lines = (line.strip() for line in read_blobs([oid])[oid].split(b"\n"))
    return [line for line in lines if line and not line.startswith(b"#")]


def approved_on_github(repo, pr, head):
    """Whether the last verdict of an owner approves exactly `head`. Comments are no verdict."""
    api = os.environ.get("GITHUB_API_URL") or "https://api.github.com"
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    verdicts = {}
    for page in range(1, 101):
        request = urllib.request.Request(
            "%s/repos/%s/pulls/%s/reviews?per_page=100&page=%d" % (api.rstrip("/"), repo, pr, page),
            headers={"Accept": "application/vnd.github+json", "User-Agent": "rustata-pr-guard"},
        )
        if token:
            request.add_unredirected_header("Authorization", "Bearer " + token)
        with urllib.request.urlopen(request, timeout=30) as response:
            reviews = json.load(response)
        # Oldest first.
        for review in reviews:
            reviewer = (review.get("user") or {}).get("id")
            if reviewer in OWNER_IDS and review["state"] in (
                "APPROVED", "CHANGES_REQUESTED", "DISMISSED",
            ):  # fmt: skip
                verdicts[reviewer] = (review["state"], review["commit_id"])
        if not reviews:
            return ("APPROVED", head) in verdicts.values()
    raise Stop("the pull request has too many reviews to read")


def arguments():
    parser = argparse.ArgumentParser(prog="pr-guard.sh", allow_abbrev=False)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--pr", required=True)
    parser.add_argument("--repo")
    parser.add_argument("--approved-sha")
    parser.add_argument("--require-empty-pending-goldens", action="store_true")
    options = parser.parse_args()
    for name in ("base", "head", "approved_sha"):
        value = getattr(options, name)
        if value is not None and not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value):
            parser.error("--%s takes a full commit id" % name.replace("_", "-"))
    if not re.fullmatch(r"[1-9][0-9]{0,9}", options.pr):
        parser.error("--pr takes the number of a pull request")
    if options.repo is not None and not re.fullmatch(r"[\w.-]+/[\w.-]+", options.repo, re.A):
        parser.error("--repo takes <owner>/<name>")
    return options


def report(title, problems, limit=100):
    print("PR-GUARD: " + title)
    for problem in problems[:limit]:
        print("PR-GUARD:   - " + problem)
    if len(problems) > limit:
        print("PR-GUARD:   - and %d more" % (len(problems) - limit))


def main():
    options = arguments()
    base, head, pr = options.base, options.head, options.pr

    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise Stop("this clone is shallow, so commits are missing: fetch the full history")
    for name, rev in (("--base", base), ("--head", head)):
        if commit_id(rev) != rev:
            raise Stop("%s %s is not a commit in this repository" % (name, rev))
    at = commit_id("refs/pull/%s/head" % pr)
    if at is None:
        raise Stop("refs/pull/%s/head is not here: fetch it first" % pr)
    if at != head:
        raise Stop("pull request %s is at %s now, not at %s" % (pr, at, head))
    count = int(git("rev-list", "--count", "%s..%s" % (base, head)))
    if count < 1:
        raise Stop("no commit to check between %s and %s" % (base, head))
    merge_bases = subprocess.run(
        ["git", "merge-base", "--all", base, head], capture_output=True
    ).stdout.decode().split()  # fmt: skip
    if not merge_bases:
        raise Stop("the pull request shares no history with the base")
    print("PR-GUARD: pull request %s, %d commit(s): %s..%s" % (pr, count, base[:12], head[:12]))

    commits = [
        line.split()
        for line in git("rev-list", "--parents", "%s..%s" % (base, head)).decode().splitlines()
    ]
    own = {commit: own_changes(commit, parents) for commit, *parents in commits}
    # More than one merge base is rare; then whatever differs from any of them counts.
    nets = [changes(merge_base, head) for merge_base in merge_bases]
    before = [tree_entries(merge_base) for merge_base in merge_bases]
    after = tree_entries(head)
    on_master = {oid for tree in before for _mode, oid in tree.values()}
    wanted = {oid for mode, oid in after.values() if mode != "160000"}
    for files in own.values():
        wanted |= {oid for _old, mode, oid in files.values() if oid and mode != "160000"}
    require_blobs(wanted)

    problems = clean_room_problems(base, head, pr, count)
    readable = not problems
    for commit, files in own.items():
        problems += mode_problems("commit " + commit[:12], files)
    for files in nets:
        problems += mode_problems("files at " + head[:12], files)
    gated = [finding for files in nets for finding in path_findings(files, after)]

    # What the clean-room guard rejects is not read any further.
    if readable:
        blobs = read_blobs(
            oid
            for files in own.values()
            for _old, mode, oid in files.values()
            if oid and mode in ORDINARY_MODES
        )
        for commit, files in own.items():
            problems += header_problems(commit, files, blobs, on_master)
        # What an ordinary commit adds was checked there.
        seen = on_master | {
            oid
            for commit, *parents in commits
            if len(parents) < 2
            for _old, _mode, oid in own[commit].values()
        }
        for files, tree in zip(nets, before):
            blobs = read_blobs(
                oid
                for old, mode, new in files.values()
                for oid in (old, new)
                if oid and mode != "160000"
            )
            # A merge can also bring back a file from before, which no commit here adds.
            others = {path: ([old], mode, new) for path, (old, mode, new) in files.items()}
            problems += header_problems(head, others, blobs, seen)
            gated += test_findings(files, tree, blobs)
        pending = pending_goldens(head)
        print("PR-GUARD: %d golden(s) still to be recorded" % len(pending))
        if options.require_empty_pending_goldens and pending:
            problems.append(
                "%s has to be empty before the merge: %d entries" % (PENDING_GOLDENS, len(pending))
            )
    else:
        print("PR-GUARD: the content of the files was not checked any further")

    if options.approved_sha not in (None, head):
        problems.append(
            "the approval is for %s, not for %s" % (options.approved_sha[:12], head[:12])
        )
    problems = list(dict.fromkeys(problems))
    gated = list(dict.fromkeys(gated))
    if gated:
        if options.approved_sha == head or (
            options.repo and approved_on_github(options.repo, pr, head)
        ):
            report("an owner approved %s, which includes:" % head[:12], gated)
        else:
            report("needs an owner's approval of %s:" % head[:12], gated)
            print("PR-GUARD: An owner approves this exact commit in a review and runs this check")
            print("PR-GUARD: again. If you didn't mean to change one of these, please undo it.")
            problems.append("%d change(s) need an owner's approval" % len(gated))
    if problems:
        report("FAILED:", problems)
        return 1
    print("PR-GUARD: passed")
    return 0


# Only objects that are here count: no replacements, and no fetch behind our back.
os.environ.update(GIT_NO_REPLACE_OBJECTS="1", GIT_NO_LAZY_FETCH="1")
sys.stdout.reconfigure(errors="backslashreplace", line_buffering=True)
try:
    sys.exit(main())
except (Stop, OSError, ValueError, LookupError, AttributeError, TypeError) as error:
    print("PR-GUARD: FAILED: %s" % shown("%s" % error or type(error).__name__))
    sys.exit(1)
PY

exec python3 -I -c "$GUARD_PY" "$@"
