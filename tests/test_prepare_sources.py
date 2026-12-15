import subprocess

import pytest

from dataloader.prepare_sources import sparse_source


def test_pinned_input_cache_is_verified_without_fetching(tmp_path):
    repo = tmp_path / "source"
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    git = ["git", "-C", str(repo)]
    data = repo / "input.csv"
    data.write_text("capacity\n1.5\n")
    subprocess.run([*git, "add", "input.csv"], check=True)
    subprocess.run([*git, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "fixture"], check=True)
    pin = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    sparse_source(repo, "invalid://no-network", pin, ["input.csv"])
    with pytest.raises(ValueError, match="missing"):
        sparse_source(repo, "invalid://no-network", pin, ["input.csv", "absent.csv"])
    with pytest.raises(ValueError, match="expected"):
        sparse_source(repo, "invalid://no-network", "0" * 40, ["input.csv"])
    data.write_text("changed")
    with pytest.raises(ValueError, match="differ"):
        sparse_source(repo, "invalid://no-network", pin, ["input.csv"])
    data.unlink()
    with pytest.raises(ValueError, match="missing"):
        sparse_source(repo, "invalid://no-network", pin, ["input.csv"])


def test_refit_cache_from_older_release_can_load_wang_source(tmp_path):
    repo = tmp_path / "source"
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    git = ["git", "-C", str(repo)]
    (repo / "data").mkdir()
    (repo / "Model").mkdir()
    (repo / "data/input.csv").write_text("capacity\n1.5\n")
    (repo / "Model/Model.py").write_text("class PINN: pass\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "fixture"], check=True)
    pin = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([*git, "sparse-checkout", "set", "--no-cone", "/data"], check=True)
    assert not (repo / "Model/Model.py").exists()
    sparse_source(repo, "invalid://no-network", pin, ["data", "Model/Model.py"])
    assert (repo / "Model/Model.py").read_text() == "class PINN: pass\n"
    assert (repo / "data/input.csv").is_file()
