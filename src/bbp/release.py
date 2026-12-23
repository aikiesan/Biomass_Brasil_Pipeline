"""Identity of the current release: `data/release/manifest.json` and the commit it was built from.

`bbp publish` writes the manifest into the release folder and copies it here. The figures, the Monitor capture
and `bbp load` all read this one file, so they agree on which release is current.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

DIRTY = "-dirty"
_HASH = re.compile(r"[0-9a-f]{7,40}")


def current_manifest_path(data_dir: Path) -> Path:
    return Path(data_dir) / "release" / "manifest.json"


def read_current_manifest(data_dir: Path) -> dict[str, Any] | None:
    """The manifest of the last published release, or None when nothing has been published."""
    p = current_manifest_path(data_dir)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def is_dirty(commit: str | None) -> bool:
    return bool(commit) and str(commit).endswith(DIRTY)


def same_commit(a: str | None, b: str | None) -> bool:
    """True when both are clean commit hashes and one abbreviates the other (at least 7 characters)."""
    if not (a and b and _HASH.fullmatch(a) and _HASH.fullmatch(b)):
        return False
    return a.startswith(b) or b.startswith(a)


def checkout_state(repo: Path) -> tuple[str, bool] | None:
    """(HEAD commit, has uncommitted or untracked files) from git itself; None when git cannot tell."""
    try:
        head, status = (subprocess.run(["git", *cmd], cwd=repo, capture_output=True, text=True, timeout=10)
                        for cmd in (["rev-parse", "HEAD"], ["status", "--porcelain"]))
    except (OSError, subprocess.SubprocessError):
        return None
    if head.returncode or status.returncode:
        return None
    return head.stdout.strip(), bool(status.stdout.strip())


def production_problems(repo: Path, data_dir: Path) -> list[str]:
    """Why this checkout must not be loaded into production; empty when it may be.

    The commit `bbp load` records must be the commit of the published manifest, from a clean tree.
    """
    from bbp.publish import git_commit

    problems = []
    path = current_manifest_path(data_dir)
    manifest = read_current_manifest(data_dir)
    published = (manifest or {}).get("git_commit")
    if manifest is None:
        problems.append(f"{path} not found: run `bbp run publish` first")
    elif not published:
        problems.append(f"{path} has no git_commit: publish again from a git checkout")
    elif is_dirty(published):
        problems.append(f"the release was published from a tree with uncommitted changes ({published})")

    state = checkout_state(repo)
    if state is None:
        problems.append(f"git cannot check that {repo} is clean (no git executable, as in the Docker image, or not "
                        "a git checkout): load from the host")
        return problems
    head, dirty = state
    if dirty:
        problems.append("the working tree has uncommitted or untracked files (see `git status`)")
    recorded = git_commit(repo)                       # what bbp.release will say; BBP_GIT_COMMIT can override it
    if (recorded or "").removesuffix(DIRTY) != head:
        problems.append(f"BBP_GIT_COMMIT ({recorded}) is not the checked-out commit ({head})")
    if published and published.removesuffix(DIRTY) != head:
        problems.append(f"the release was published from {published}, but {head} is checked out")
    return problems
