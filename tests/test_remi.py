from remi_music.config import load_settings


def test_home_selection_preserves_old_library(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("remi_music.config.load_dotenv", lambda: None)
    for name in ("REMI_HOME", "THEMUSIC_HOME"):
        monkeypatch.delenv(name, raising=False)
    legacy = tmp_path / ".themusic"
    legacy.mkdir()
    assert load_settings().home == legacy
    assert not (tmp_path / ".remi").exists()
    legacy.rename(tmp_path / ".remi")
    assert load_settings().home == tmp_path / ".remi"
    monkeypatch.setenv("THEMUSIC_HOME", "~/custom")
    assert load_settings().home == tmp_path / "custom"
    monkeypatch.setenv("REMI_HOME", "~/chosen")
    assert load_settings().home == tmp_path / "chosen"
