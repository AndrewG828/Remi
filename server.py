"""The hosted app. Vercel starts this file and sets the variables it reads."""

import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
os.environ["TZ"] = "EST5EDT,M3.2.0,M11.1.0"
time.tzset()

from remi_music.config import load_settings  # noqa: E402
from remi_music.match import load_matcher  # noqa: E402
from remi_music.storage import Postgres  # noqa: E402
from remi_music.web.hosted import create_hosted_app  # noqa: E402

os.environ.setdefault("REMI_HOME", "/tmp/remi")
app = create_hosted_app(load_settings(), f"https://{os.environ['VERCEL_PROJECT_PRODUCTION_URL']}",
                        Postgres(os.environ["DATABASE_URL"]))
threading.Thread(target=load_matcher, daemon=True).start()
