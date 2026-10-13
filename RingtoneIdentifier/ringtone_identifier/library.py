"""Persistent local fingerprint index."""

import json
from collections import defaultdict
from pathlib import Path
from typing import cast

from .audio import load_audio
from .config import INDEX_PATH, RINGTONES_DIR
from .fingerprint import extract_fingerprint
from .models import AudioFeatures, Library


def load_library() -> Library:
    try:
        data = json.loads(INDEX_PATH.read_text(encoding="utf-8")) if INDEX_PATH.exists() else {}
        return cast(Library, data)
    except (OSError, json.JSONDecodeError):
        return {}


def save_library(library: Library) -> None:
    INDEX_PATH.write_text(json.dumps(library, indent=2), encoding="utf-8")


def add_audio(path: str | Path) -> tuple[str, AudioFeatures]:
    samples, _ = load_audio(path)
    feature = extract_fingerprint(samples)
    if len(feature["hashes"]) < 20:
        raise ValueError("This recording is too short or quiet to create a useful fingerprint.")
    source = Path(path)
    name = source.stem
    target = RINGTONES_DIR / f"{name}{source.suffix.lower()}"
    if source.resolve() != target.resolve():
        target.write_bytes(source.read_bytes())
    library = load_library()
    index: defaultdict[str, list[int]] = defaultdict(list)
    for key, frame in feature["hashes"]:
        index[key].append(frame)
    library[name] = {
        "file": str(target.relative_to(RINGTONES_DIR.parent.parent)),
        "duration": feature["duration"],
        "peak_count": feature["peak_count"],
        "hash_count": len(feature["hashes"]),
        "index": dict(index),
    }
    save_library(library)
    return name, feature
