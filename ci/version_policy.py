"""Check that toolkit version bumps are the next SemVer release.

A release is ``MAJOR.MINOR.PATCH``. From ``X.Y.Z`` the only allowed
next releases are ``X.Y.(Z+1)``, ``X.(Y+1).0``, and ``(X+1).0.0``.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

_RELEASE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_VERSION_LINE = re.compile(r'(?m)^version = "([^"]+)"')

Release = tuple[int, int, int]


class VersionPolicyError(Exception):
    """A version change violates the toolkit release policy."""


def parse_release(version: str) -> Release:
    """Parse a plain ``MAJOR.MINOR.PATCH`` release.

    Args:
        version: Version string from ``pyproject.toml``.

    Returns:
        The major, minor, and patch numbers.

    Raises:
        VersionPolicyError: The string is not a plain release.
    """
    match = _RELEASE.fullmatch(version)
    if match is None:
        raise VersionPolicyError(
            f"{version!r} is not a MAJOR.MINOR.PATCH release."
        )
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def format_release(release: Release) -> str:
    """Format a release tuple as ``MAJOR.MINOR.PATCH``."""
    major, minor, patch = release
    return f"{major}.{minor}.{patch}"


def legal_successors(version: str) -> set[Release]:
    """Return the three releases that may follow ``version``."""
    major, minor, patch = parse_release(version)
    return {
        (major, minor, patch + 1),
        (major, minor + 1, 0),
        (major + 1, 0, 0),
    }


def is_adjacent_upgrade(old: str, new: str) -> bool:
    """Return whether ``new`` is the next patch, minor, or major."""
    return parse_release(new) in legal_successors(old)


def _allowed_versions(old: str) -> str:
    successors = sorted(legal_successors(old))
    return ", ".join(format_release(item) for item in successors)


def evaluate_pull_request(
    *,
    toolkit_changed: bool,
    base_version: str,
    head_version: str,
) -> None:
    """Apply the pull-request version rules.

    Args:
        toolkit_changed: Whether ``toolkit/ThreeWToolkit`` differs
            from the base commit.
        base_version: Version on the base branch.
        head_version: Version on the pull-request head.

    Raises:
        VersionPolicyError: The version change does not match the
            toolkit diff.
    """
    version_changed = base_version != head_version
    if toolkit_changed and not version_changed:
        raise VersionPolicyError(
            "Changes under toolkit/ThreeWToolkit require a version "
            f"bump from {base_version!r}. Allowed: "
            f"{_allowed_versions(base_version)}."
        )
    if toolkit_changed and not is_adjacent_upgrade(base_version, head_version):
        raise VersionPolicyError(
            f"Version {base_version!r} -> {head_version!r} is not the "
            "next patch, minor, or major release. Allowed: "
            f"{_allowed_versions(base_version)}."
        )
    if not toolkit_changed and version_changed:
        raise VersionPolicyError(
            f"Version changed from {base_version!r} to {head_version!r} "
            "without changes under toolkit/ThreeWToolkit."
        )


def evaluate_publish(*, old_version: str, new_version: str) -> None:
    """Require ``new_version`` to be the next release.

    Args:
        old_version: Version on the parent commit. Empty when missing.
        new_version: Version on the commit being published.

    Raises:
        VersionPolicyError: The previous version is missing or the
            bump is not the next release.
    """
    if not old_version:
        raise VersionPolicyError(
            "The previous version in HEAD^:pyproject.toml is missing."
        )
    if not is_adjacent_upgrade(old_version, new_version):
        raise VersionPolicyError(
            f"Version {old_version!r} -> {new_version!r} is not the "
            "next patch, minor, or major release. Allowed: "
            f"{_allowed_versions(old_version)}."
        )


def read_version(text: str) -> str:
    """Read the ``version`` assignment from ``pyproject.toml`` text.

    Args:
        text: Full text of a ``pyproject.toml`` file.

    Returns:
        The version string.

    Raises:
        VersionPolicyError: The version line is missing.
    """
    match = _VERSION_LINE.search(text)
    if match is None:
        raise VersionPolicyError(
            'Could not find a line starting with: version = "..." '
            "in pyproject.toml."
        )
    return match.group(1)


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or "git command failed"
        raise VersionPolicyError(detail)
    return result.stdout


def _toolkit_changed(base: str, head: str) -> bool:
    names = _git(
        "diff",
        "--name-only",
        base,
        head,
        "--",
        "toolkit/ThreeWToolkit",
    )
    return bool(names.strip())


def check_pull_request(base: str, head: str) -> None:
    """Compare ``head`` with ``base`` and enforce the rules."""
    base_version = read_version(_git("show", f"{base}:pyproject.toml"))
    head_version = read_version(_git("show", f"{head}:pyproject.toml"))
    toolkit_changed = _toolkit_changed(base, head)
    evaluate_pull_request(
        toolkit_changed=toolkit_changed,
        base_version=base_version,
        head_version=head_version,
    )
    if base_version == head_version:
        change = f"{head_version} unchanged"
    else:
        change = f"{base_version} -> {head_version}"
    print(f"Version check passed: {change}.")


def check_publish(old_rev: str, pyproject: Path | None = None) -> None:
    """Enforce the next-release rule for the commit being published.

    Args:
        old_rev: Commit that main pointed at before the push.
        pyproject: Working-tree ``pyproject.toml``. Defaults to
            the current directory.
    """
    path = pyproject or Path("pyproject.toml")
    new_version = read_version(path.read_text(encoding="utf-8"))
    previous = subprocess.run(
        ["git", "show", f"{old_rev}:pyproject.toml"],
        check=False,
        capture_output=True,
        text=True,
    )
    old_version = ""
    if previous.returncode == 0:
        old_version = read_version(previous.stdout)
    evaluate_publish(old_version=old_version, new_version=new_version)
    print(f"Version bump {old_version} -> {new_version} is allowed.")


def main(argv: list[str] | None = None) -> int:
    """Run the ``pr`` or ``publish`` check.

    Args:
        argv: Arguments, excluding the program name.

    Returns:
        ``0`` when the check passes, ``1`` when it fails.
    """
    parser = argparse.ArgumentParser(
        description="Check ThreeWToolkit version bumps."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    pull_request = subparsers.add_parser(
        "pr",
        help="Check a merge result against its base commit.",
    )
    pull_request.add_argument("--base", required=True, help="Base commit.")
    pull_request.add_argument(
        "--head",
        required=True,
        help="Merge commit that would land on the base branch.",
    )
    publish = subparsers.add_parser(
        "publish",
        help="Check the push against the previous main commit.",
    )
    publish.add_argument(
        "--old",
        required=True,
        help="Commit main pointed at before this push.",
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "pr":
            check_pull_request(args.base, args.head)
        else:
            check_publish(args.old)
    except VersionPolicyError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
