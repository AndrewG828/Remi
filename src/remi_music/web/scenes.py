"""Optional on-device sentence matching for descriptions that lack explicit mood words."""

import json
import re
import subprocess
import sys
import threading

from ..models import Intent

# Short examples are semantic anchors, not trigger phrases. Compare against the
# runner-up as well as an absolute threshold to avoid guessing on vague requests.
SCENES = {
    "focus": ("concentrating on homework in the library", "writing code without distractions"),
    "workout": ("lifting weights at the gym", "running on the treadmill"),
    "sleep": ("falling asleep in bed", "drifting off under the blankets"),
    "chill": ("unwinding on the couch after a long day", "taking it easy and decompressing"),
    "party": ("getting everyone onto the dance floor", "a crowded club with friends"),
    "driving": ("cruising down the highway with the windows down", "a long ride in the car"),
    "late night": ("city lights after midnight", "alone on empty streets after dark"),
    "summer": ("lounging by the pool in the sunshine", "warm ocean breeze on vacation"),
    "sad": ("missing someone after a breakup", "crying alone with a broken heart"),
    "romantic": ("a candlelit date for two", "falling in love with someone"),
    "nostalgic": ("remembering the good old days", "memories of growing up with my friends"),
    "dreamy": ("floating through space", "weightless among the clouds"),
}

# Pass text only via stdin, never in the executable program or process arguments.
_SWIFT = """
import Foundation
import NaturalLanguage
guard let model = NLEmbedding.sentenceEmbedding(for: .english) else { exit(1) }
let input = FileHandle.standardInput.readDataToEndOfFile()
let texts = try JSONDecoder().decode([String].self, from: input)
let scores = texts.dropFirst().map { 1.0 - model.distance(between: texts[0], and: $0) }
FileHandle.standardOutput.write(try JSONEncoder().encode(scores))
"""
_lock = threading.Lock()


def _scores(text: str) -> list[float]:
    if sys.platform != "darwin" or not _lock.acquire(timeout=0.3):
        return []
    try:
        texts = [text, *(example for examples in SCENES.values() for example in examples)]
        result = subprocess.run(
            ["/usr/bin/swift", "-e", _SWIFT], input=json.dumps(texts), capture_output=True,
            text=True, check=True, timeout=3,
        )
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    finally:
        _lock.release()


def enrich(intent: Intent) -> None:
    """Prefer explicit instructions. Never infer a mood from a song title or negation."""
    if intent.moods or intent.genres:
        return
    text = intent.raw_prompt.casefold()
    for name in [*(t.name for t in intent.reference_tracks), *intent.seed_artists]:
        text = text.replace(name.casefold(), " ")
    text = re.sub(r"\b(make|me|a|playlist|songs?|music|like|by|vibes?|mix|please|for|some)\b", " ", text)
    text = " ".join(text.split()).strip(" ,.!?")
    if len(text.split()) < 3 or re.search(r"\b(no|not|never|without|avoid|less|don.t|except)\b", text):
        return
    scores = _scores(text)
    if len(scores) != 2 * len(SCENES):
        return
    ranked = sorted(((max(scores[2*n:2*n+2]), label) for n, label in enumerate(SCENES)),
                    reverse=True)
    best, label = ranked[0]
    if best >= 0.20 and best - ranked[1][0] >= 0.09:
        intent.moods.append(label)
