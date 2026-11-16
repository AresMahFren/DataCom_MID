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
        library = cast(Library, data)
    except (OSError, json.JSONDecodeError):
        library = {}

    # Audio files can be copied into the ringtone folder without using the
    # Import button. Make those tracks searchable by building their missing
    # fingerprints when the library is loaded.
    known_names = {name.casefold() for name in library}
    changed = False
    supported = {".wav", ".flac", ".ogg", ".aiff", ".aif", ".mp3"}
    for path in RINGTONES_DIR.iterdir():
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        if path.stem.casefold() in known_names:
            continue
        try:
            samples, _ = load_audio(path)
            feature = extract_fingerprint(samples)
            if len(feature["hashes"]) < 20:
                continue
            index: defaultdict[str, list[int]] = defaultdict(list)
            for key, frame in feature["hashes"]:
                index[key].append(frame)
            library[path.stem] = {
                "file": str(path.relative_to(RINGTONES_DIR.parent.parent)),
                "duration": feature["duration"],
                "peak_count": feature["peak_count"],
                "hash_count": len(feature["hashes"]),
                "index": dict(index),
            }
            known_names.add(path.stem.casefold())
            changed = True
        except (OSError, ValueError, RuntimeError):
            # Keep other tracks available if one file is unreadable.
            continue
    if changed:
        save_library(library)
    return library


def save_library(library: Library) -> None:
    INDEX_PATH.write_text(json.dumps(library, indent=2), encoding="utf-8")


def add_audio(path: str | Path) -> tuple[str, AudioFeatures]:
    samples, _ = load_audio(path)
    feature = extract_fingerprint(samples)
    if len(feature["hashes"]) < 20:
        raise ValueError("This recording is too short or quiet to create a useful fingerprint.")
    library = load_library()
    source = Path(path)
    name = source.stem
    target = RINGTONES_DIR / f"{name}{source.suffix.lower()}"
    if source.resolve() != target.resolve():
        target.write_bytes(source.read_bytes())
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
