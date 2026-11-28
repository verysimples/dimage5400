from dimage5400 import paths


def test_the_users_file_wins_over_the_bundled_copy(tmp_path, monkeypatch) -> None:
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    (bundled / "film_profile.npy").write_bytes(b"b")
    monkeypatch.setattr(paths, "BUNDLED_DIR", bundled)
    user = tmp_path / "user" / "film_profile.npy"
    assert paths.readable(user) == bundled / "film_profile.npy"
    user.parent.mkdir()
    user.write_bytes(b"u")
    assert paths.readable(user) == user
    assert paths.readable(tmp_path / "user" / "calibration.npz") is None
