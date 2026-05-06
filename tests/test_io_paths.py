from valuebind.io.paths import ensure_dir, repo_root


def test_repo_root_points_to_code_tree():
    root = repo_root()
    assert (root / "setup.py").is_file()
    assert (root / "valuebind").is_dir()


def test_ensure_dir(tmp_path):
    p = ensure_dir(tmp_path / "nested" / "dir")
    assert p.is_dir()
