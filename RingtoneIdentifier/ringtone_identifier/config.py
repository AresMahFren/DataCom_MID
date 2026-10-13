"""Application paths and DSP parameters."""

from pathlib import Path

APP_NAME = "Ringtone Identifier"
BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_DIR = BASE_DIR / "database"
RINGTONES_DIR = DATABASE_DIR / "ringtones"
FINGERPRINTS_DIR = DATABASE_DIR / "features"
RECORDINGS_DIR = BASE_DIR / "recordings"
INDEX_PATH = FINGERPRINTS_DIR / "fingerprints.json"

SAMPLE_RATE = 22_050
FRAME_SIZE = 2048
HOP_SIZE = 512
FAN_VALUE = 8
TARGET_ZONE = (2, 36)  # target frames after an anchor
PEAK_NEIGHBORHOOD = (17, 13)  # time frames, frequency bins
MAX_PEAKS_PER_FRAME = 5
MIN_MATCHES = 12
UNKNOWN_SCORE = 0.12
RECORD_SECONDS = 12

for directory in (RINGTONES_DIR, FINGERPRINTS_DIR, RECORDINGS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
