"""Tests for the toolkit version policy."""

import subprocess
from pathlib import Path

import pytest

from ci.version_policy import (
    VersionPolicyError,
    check_publish,
    check_pull_request,
    evaluate_publish,
    evaluate_pull_request,
    is_adjacent_upgrade,
    parse_release,
    read_version,
)


class TestParseRelease:
    """Parsing of plain MAJOR.MINOR.PATCH versions."""

    def test_accepts_plain_release(self) -> None:
        """A plain release splits into three integers."""
        assert parse_release("3.3.0") == (3, 3, 0)

    def test_rejects_prerelease(self) -> None:
        """Pre-release suffixes are not release versions."""
        with pytest.raises(VersionPolicyError, match="MAJOR.MINOR.PATCH"):
            parse_release("3.3.0-rc.1")

    def test_rejects_leading_zero(self) -> None:
        """Leading zeros are not part of a plain release."""
        with pytest.raises(VersionPolicyError, match="MAJOR.MINOR.PATCH"):
            parse_release("03.1.0")

    def test_rejects_short_version(self) -> None:
        """A version with fewer than three components is rejected."""
        with pytest.raises(VersionPolicyError, match="MAJOR.MINOR.PATCH"):
            parse_release("3.3")


class TestAdjacentUpgrade:
    """The only allowed move is the next patch, minor, or major."""

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            ("3.3.0", "3.3.1"),
            ("3.3.0", "3.4.0"),
            ("3.3.0", "4.0.0"),
            ("3.2.5", "3.2.6"),
            ("3.2.5", "3.3.0"),
            ("3.2.5", "4.0.0"),
        ],
    )
    def test_allows_next_release(self, old: str, new: str) -> None:
        """Each component may advance by one, resetting lower parts."""
        assert is_adjacent_upgrade(old, new)

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            ("3.0.0", "5.0.0"),
            ("3.1.2", "3.1.4"),
            ("3.2.5", "3.3.5"),
            ("3.2.5", "3.2.7"),
            ("3.3.0", "3.2.9"),
            ("3.3.0", "3.3.0"),
        ],
    )
    def test_rejects_skip_and_downgrade(self, old: str, new: str) -> None:
        """Skipped numbers and downgrades are not the next release."""
        assert not is_adjacent_upgrade(old, new)

    def test_rejects_prerelease(self) -> None:
        """A pre-release is not a legal successor."""
        with pytest.raises(VersionPolicyError, match="MAJOR.MINOR.PATCH"):
            is_adjacent_upgrade("3.3.0", "3.3.1-rc.1")


class TestPullRequestPolicy:
    """Version rules for a pull request into main."""

    def test_toolkit_change_without_bump_fails(self) -> None:
        """Toolkit edits require a version bump."""
        with pytest.raises(VersionPolicyError, match="require a version bump"):
            evaluate_pull_request(
                toolkit_changed=True,
                base_version="3.3.0",
                head_version="3.3.0",
            )

    @pytest.mark.parametrize("head_version", ["3.3.1", "3.4.0", "4.0.0"])
    def test_toolkit_change_with_adjacent_bump_passes(
        self, head_version: str
    ) -> None:
        """A toolkit change with the next release passes."""
        evaluate_pull_request(
            toolkit_changed=True,
            base_version="3.3.0",
            head_version=head_version,
        )

    def test_toolkit_change_with_skipped_bump_fails(self) -> None:
        """A toolkit change cannot skip a release."""
        with pytest.raises(VersionPolicyError, match="not the next"):
            evaluate_pull_request(
                toolkit_changed=True,
                base_version="3.2.5",
                head_version="3.2.7",
            )

    def test_no_toolkit_change_without_bump_passes(self) -> None:
        """An unchanged toolkit may keep the same version."""
        evaluate_pull_request(
            toolkit_changed=False,
            base_version="3.3.0",
            head_version="3.3.0",
        )

    def test_no_toolkit_change_with_bump_fails(self) -> None:
        """A version bump without toolkit edits is rejected."""
        with pytest.raises(VersionPolicyError, match="without changes"):
            evaluate_pull_request(
                toolkit_changed=False,
                base_version="3.3.0",
                head_version="3.3.1",
            )


class TestPublishPolicy:
    """Version rules for the publish workflow."""

    def test_accepts_adjacent_bump(self) -> None:
        """The next release may be published."""
        evaluate_publish(old_version="3.3.0", new_version="3.3.1")

    def test_rejects_skip(self) -> None:
        """A skipped patch cannot be published."""
        with pytest.raises(VersionPolicyError, match="not the next"):
            evaluate_publish(old_version="3.2.5", new_version="3.2.7")

    def test_rejects_missing_previous(self) -> None:
        """Publishing requires a previous version to compare with."""
        with pytest.raises(VersionPolicyError, match="previous version"):
            evaluate_publish(old_version="", new_version="3.3.1")

    def test_rejects_prerelease(self) -> None:
        """A pre-release cannot be published by this check."""
        with pytest.raises(VersionPolicyError, match="MAJOR.MINOR.PATCH"):
            evaluate_publish(old_version="3.3.0", new_version="3.3.1-rc.1")


class TestReadVersion:
    """Reading the version assignment from pyproject.toml text."""

    def test_reads_version_line(self) -> None:
        """The first version assignment is returned."""
        text = '[project]\nversion = "3.3.0"\n'
        assert read_version(text) == "3.3.0"

    def test_missing_version_line_fails(self) -> None:
        """Text without a version assignment is rejected."""
        text = '[project]\nname = "ThreeWToolkit"\n'
        with pytest.raises(VersionPolicyError, match="version = "):
            read_version(text)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        [
            "git",
            "-c",
            "user.email=test@example.com",
            "-c",
            "user.name=Test",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


class TestCheckPublish:
    """The publish command compares against the given old commit."""

    def test_uses_old_commit_when_parent_has_the_same_version(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The given commit is the previous release."""
        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init")
        pyproject = repo / "pyproject.toml"
        pyproject.write_text('version = "1.0.0"\n', encoding="utf-8")
        _git(repo, "add", "pyproject.toml")
        _git(repo, "commit", "-m", "base")
        previous_main = _git(repo, "rev-parse", "HEAD")

        pyproject.write_text('version = "1.0.1"\n', encoding="utf-8")
        _git(repo, "add", "pyproject.toml")
        _git(repo, "commit", "-m", "bump")

        pyproject.write_text('version = "1.0.1"\n\n', encoding="utf-8")
        _git(repo, "add", "pyproject.toml")
        _git(repo, "commit", "-m", "follow-up")

        monkeypatch.chdir(repo)
        check_publish(previous_main)


def _commit(repo: Path, files: dict[str, str], message: str) -> None:
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)


class TestCheckPullRequest:
    """The pr command compares a PR merge commit with its first parent."""

    @pytest.fixture
    def repo(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """Return a repo on ``main`` at version 1.0.0 with a toolkit file."""
        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-b", "main")
        _commit(
            repo,
            {
                "pyproject.toml": 'version = "1.0.0"\n',
                "toolkit/ThreeWToolkit/a.py": "a\n",
            },
            "base",
        )
        monkeypatch.chdir(repo)
        return repo

    def _release_on_main(self, repo: Path) -> None:
        _git(repo, "checkout", "-q", "main")
        _commit(
            repo,
            {
                "pyproject.toml": 'version = "1.0.1"\n',
                "toolkit/ThreeWToolkit/a.py": "a\nb\n",
            },
            "release on main",
        )

    def _merge_into_main(self, repo: Path, branch: str) -> None:
        _git(repo, "checkout", "-q", "--detach", "main")
        _git(repo, "merge", "--no-ff", "--no-edit", branch)

    def test_branch_behind_main_without_toolkit_change_passes(
        self, repo: Path
    ) -> None:
        """Main's own release is not counted as part of the PR."""
        _git(repo, "checkout", "-q", "-b", "docs")
        _commit(repo, {"README.md": "docs\n"}, "docs")
        self._release_on_main(repo)
        self._merge_into_main(repo, "docs")
        check_pull_request("HEAD^1", "HEAD")

    def test_toolkit_change_with_next_release_passes(self, repo: Path) -> None:
        """A toolkit change merged with the next release passes."""
        _git(repo, "checkout", "-q", "-b", "feature")
        _commit(
            repo,
            {
                "pyproject.toml": 'version = "1.1.0"\n',
                "toolkit/ThreeWToolkit/c.py": "c\n",
            },
            "feature",
        )
        self._merge_into_main(repo, "feature")
        check_pull_request("HEAD^1", "HEAD")

    def test_same_bump_already_on_main_fails(self, repo: Path) -> None:
        """A PR whose bump was already used on main needs a new one."""
        _git(repo, "checkout", "-q", "-b", "feature")
        _commit(
            repo,
            {
                "pyproject.toml": 'version = "1.0.1"\n',
                "toolkit/ThreeWToolkit/c.py": "c\n",
            },
            "feature",
        )
        self._release_on_main(repo)
        self._merge_into_main(repo, "feature")
        with pytest.raises(VersionPolicyError, match="require a version bump"):
            check_pull_request("HEAD^1", "HEAD")
