"""Sparse time-frequency constellation fingerprint extraction and matching."""

from collections import Counter

import numpy as np
from scipy.ndimage import maximum_filter

from .audio import stft_magnitude
from .config import (
    FAN_VALUE,
    MAX_PEAKS_PER_FRAME,
    MIN_MATCHES,
    PEAK_NEIGHBORHOOD,
    TARGET_ZONE,
    UNKNOWN_SCORE,
)
from .models import AudioFeatures, Fingerprint, Library, MatchResult


def find_peaks(magnitude: np.ndarray) -> list[tuple[int, int]]:
    """Pick prominent local maxima, suppressing weak bins and busy frames."""
    if magnitude.size == 0:
        return []
    # Ignore DC and very high bins; a relative floor adapts to recording gain.
    usable = magnitude[1:]
    floor = max(float(np.percentile(usable, 78)), float(usable.max()) * 0.025)
    local_max = maximum_filter(magnitude, size=PEAK_NEIGHBORHOOD, mode="nearest")
    candidate_mask = (magnitude == local_max) & (magnitude >= floor)
    candidate_mask[0] = False
    peaks: list[tuple[int, int]] = []
    for frame in range(magnitude.shape[1]):
        bins = np.flatnonzero(candidate_mask[:, frame])
        if bins.size:
            strongest = bins[np.argsort(magnitude[bins, frame])[-MAX_PEAKS_PER_FRAME:]]
            peaks.extend((int(frame), int(freq)) for freq in strongest)
    return sorted(peaks)


def make_fingerprints(magnitude: np.ndarray) -> list[Fingerprint]:
    """Hash anchor/target frequency bins and their time separation."""
    peaks = find_peaks(magnitude)
    by_frame: dict[int, list[int]] = {}
    for frame, frequency in peaks:
        by_frame.setdefault(frame, []).append(frequency)
    result: list[tuple[str, int]] = []
    frames = sorted(by_frame)
    cursor = 0
    for anchor_frame in frames:
        while cursor < len(frames) and frames[cursor] <= anchor_frame:
            cursor += 1
        targets: list[tuple[int, int]] = []
        for target_frame in frames[cursor:]:
            delta = target_frame - anchor_frame
            if delta > TARGET_ZONE[1]:
                break
            if delta >= TARGET_ZONE[0]:
                targets.extend((target_frame, f) for f in by_frame[target_frame])
        for target_frame, target_frequency in targets[:FAN_VALUE]:
            for anchor_frequency in by_frame[anchor_frame]:
                delta = target_frame - anchor_frame
                key = f"{anchor_frequency}:{target_frequency}:{delta}"
                result.append((key, anchor_frame))
    return result


def extract_fingerprint(samples: np.ndarray) -> AudioFeatures:
    times, frequencies, magnitude = stft_magnitude(samples)
    fingerprints = make_fingerprints(magnitude)
    return {
        "hashes": fingerprints,
        "duration": float(samples.size / 22_050),
        "peak_count": len(find_peaks(magnitude)),
        "times": times,
        "frequencies": frequencies,
        "magnitude": magnitude,
        "peaks": find_peaks(magnitude),
    }


def match_fingerprints(query_hashes: list[Fingerprint], library: Library) -> list[MatchResult]:
    """Rank tracks by tolerant peak-pair matches and clustered time offsets."""
    if not query_hashes or not library:
        return []
    results: list[MatchResult] = []
    query_hash_count = len(query_hashes)
    for name, reference in library.items():
        offsets: Counter[int] = Counter()
        for key, query_frame in query_hashes:
            try:
                anchor_bin, target_bin, delta_bin = (int(part) for part in key.split(":"))
            except ValueError:
                continue
            matched_reference_frames: set[int] = set()
            # Speaker and microphone responses move a spectral peak by a few FFT bins.
            # Accept neighbouring bins and a small target-delay variation, then vote once
            # per reference frame so tolerant lookups do not inflate the match count.
            for anchor_shift in (-1, 0, 1):
                for target_shift in (-1, 0, 1):
                    for delay_shift in (-1, 0, 1):
                        nearby_key = (
                            f"{anchor_bin + anchor_shift}:"
                            f"{target_bin + target_shift}:"
                            f"{delta_bin + delay_shift}"
                        )
                        matched_reference_frames.update(
                            reference.get("index", {}).get(nearby_key, [])
                        )
            for reference_frame in matched_reference_frames:
                offsets[reference_frame - query_frame] += 1
        if not offsets:
            results.append({"name": name, "score": 0.0, "matches": 0, "offset": 0, "consistency": 0.0})
            continue
        # Combine votes in a +/- one-frame window to tolerate capture/STFT alignment drift.
        offset = max(offsets, key=lambda candidate: sum(
            offsets.get(candidate + shift, 0) for shift in (-1, 0, 1)
        ))
        support = sum(offsets.get(offset + shift, 0) for shift in (-1, 0, 1))
        # A short excerpt may match a small part of a longer query/reference. Normalize
        # against the shorter fingerprint set rather than penalizing that duration mismatch.
        reference_count = max(1, int(reference.get("hash_count", 1)))
        coverage = min(1.0, support / max(1, min(query_hash_count, reference_count)))
        consistency = support / max(1, sum(offsets.values()))
        score = min(1.0, coverage * (0.85 + 0.15 * consistency))
        results.append({"name": name, "score": score, "matches": support, "offset": offset, "consistency": consistency})
    return sorted(results, key=lambda row: (row["score"], row["matches"]), reverse=True)


def accepted_match(results: list[MatchResult]) -> MatchResult | None:
    if not results or results[0]["matches"] < MIN_MATCHES or results[0]["score"] < UNKNOWN_SCORE:
        return None
    return results[0]
