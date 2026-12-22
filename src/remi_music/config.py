from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    spotify_client_id: str
    spotify_redirect_uri: str
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    embedding_model: str
    home: Path
    llm_edit: bool = True  # let the LLM pick the final songs, not only read unusual requests

    @property
    def token_path(self) -> Path:
        return self.home / "spotify_token.json"

    @property
    def cache_path(self) -> Path:
        return self.home / "cache.sqlite3"

    @property
    def usage_path(self) -> Path:
        return self.home / "spotify_usage.sqlite3"

    @property
    def history_path(self) -> Path:
        return self.home / "history.json"

    def require(self, *names: str) -> None:
        missing = [n for n in names if not getattr(self, n)]
        if missing:
            env = ", ".join(n.upper() for n in missing)
            raise RuntimeError(f"Missing config: {env}. Set it in .env (see .env.example).")


def load_settings() -> Settings:
    load_dotenv()
    configured = os.getenv("REMI_HOME") or os.getenv("THEMUSIC_HOME")
    home = Path(configured or "~/.remi").expanduser()
    if not configured and not home.exists():
        legacy = Path.home() / ".themusic"
        if legacy.is_dir():
            home = legacy
    home.mkdir(parents=True, exist_ok=True)
    return Settings(
        spotify_client_id=os.getenv("SPOTIFY_CLIENT_ID", ""),
        spotify_redirect_uri=os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8888/callback"),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        llm_model=os.getenv("LLM_MODEL", ""),
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        home=home,
        llm_edit=os.getenv("LLM_EDIT", "on").lower() not in ("off", "0", "false", "no"),
    )
