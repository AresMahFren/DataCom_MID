"""Shared concrete data types used by the audio and matching pipeline."""

from typing import TypedDict

import numpy as np

Fingerprint = tuple[str, int]
Peak = tuple[int, int]


class AudioFeatures(TypedDict):
    hashes: list[Fingerprint]
    duration: float
    peak_count: int
    times: np.ndarray
    frequencies: np.ndarray
    magnitude: np.ndarray
    peaks: list[Peak]


class TrackEntry(TypedDict):
    file: str
    duration: float
    peak_count: int
    hash_count: int
    index: dict[str, list[int]]


class MatchResult(TypedDict):
    name: str
    score: float
    matches: int
    offset: int
    consistency: float


Library = dict[str, TrackEntry]
