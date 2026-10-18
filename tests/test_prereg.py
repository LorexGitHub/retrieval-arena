"""No confirmation query gets a verdict or a score before the analysis plan is frozen under the tag
prereg-analysis (spec amendments §9 step 5; review board pre-run step 9)."""
import subprocess

import pytest

from arena import cli, config, prereg

from .test_query_sets import EXPLORATION, qids, two_sets  # noqa: F401


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "arena").mkdir(parents=True)
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "test")
    git(root, "config", "user.email", "test@example.com")
    for f in (*prereg.ANALYSIS_CODE, "arena/llm.py"):
        (root / f).write_text(f"# {f}\n")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "analysis code")
    return root


def commit(root, path, text):
    (root / path).write_text(text)
    git(root, "commit", "-q", "-am", f"change {path}")


def test_without_the_tag_it_refuses_and_names_the_tag(repo):
    with pytest.raises(prereg.NotFrozen, match="prereg-analysis does not exist"):
        prereg.require_frozen(repo)


def test_a_directory_outside_git_is_refused(tmp_path):
    with pytest.raises(prereg.NotFrozen, match="not a git checkout"):
        prereg.require_frozen(tmp_path)


def test_a_tag_on_another_branch_is_refused(repo):
    git(repo, "checkout", "-q", "-b", "other")
    commit(repo, "arena/llm.py", "# elsewhere\n")
    git(repo, "tag", prereg.TAG)
    git(repo, "checkout", "-q", "main")
    with pytest.raises(prereg.NotFrozen, match="not an ancestor of HEAD"):
        prereg.require_frozen(repo)


def test_the_tag_at_head_with_clean_files_passes(repo):
    git(repo, "tag", prereg.TAG)
    prereg.require_frozen(repo)


def test_an_uncommitted_edit_of_the_analysis_code_is_refused(repo):
    git(repo, "tag", prereg.TAG)
    (repo / "arena/score.py").write_text("# edited\n")
    with pytest.raises(prereg.NotFrozen, match="arena/score.py") as e:
        prereg.require_frozen(repo)
    assert "arena/stats.py" not in str(e.value)


def test_analysis_code_changed_after_the_tag_is_refused(repo):
    git(repo, "tag", prereg.TAG)
    commit(repo, "arena/stats.py", "# changed\n")
    with pytest.raises(prereg.NotFrozen, match="arena/stats.py"):
        prereg.require_frozen(repo)


def test_other_code_may_change_after_the_tag(repo):
    git(repo, "tag", prereg.TAG)
    commit(repo, "arena/llm.py", "# transport fix\n")
    prereg.require_frozen(repo)


def refuse(root=None):
    raise prereg.NotFrozen("the confirmation queries are scored only under the frozen analysis plan")


@pytest.fixture
def not_frozen(monkeypatch):
    monkeypatch.setattr(prereg, "require_frozen", refuse)


def trials():
    return config.dataset_dir("repliqa") / "trials.parquet"


def test_exploration_verdicts_need_no_tag(two_sets, not_frozen):  # noqa: F811
    cli.main(["generate", "--dataset", "repliqa"])
    assert cli.main(["judge", "--dataset", "repliqa", "--set", "exploration", "--no-secondary"]) == 0
    assert qids("judgments") == EXPLORATION
    assert cli.main(["score", "--dataset", "repliqa"]) == 0
    assert trials().exists()


@pytest.mark.parametrize("query_set", [[], ["--set", "confirmation"]])
def test_confirmation_verdicts_need_the_tag(two_sets, not_frozen, query_set, capsys):  # noqa: F811
    cli.main(["generate", "--dataset", "repliqa"])
    assert cli.main(["judge", "--dataset", "repliqa", "--no-secondary", *query_set]) == 1
    assert qids("judgments") == set()
    assert "frozen analysis plan" in capsys.readouterr().out


def test_score_refuses_once_a_confirmation_query_has_a_verdict(two_sets, monkeypatch, capsys):  # noqa: F811
    cli.main(["generate", "--dataset", "repliqa"])
    cli.main(["judge", "--dataset", "repliqa", "--no-secondary"])  # the guard of tmp_data passes
    assert qids("judgments") - EXPLORATION
    monkeypatch.setattr(prereg, "require_frozen", refuse)
    assert cli.main(["score", "--dataset", "repliqa"]) == 1
    assert not trials().exists()
    assert "frozen analysis plan" in capsys.readouterr().out
