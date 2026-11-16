"""Sparse time-frequency constellation fingerprint extraction and matching."""

from collections import Counter
from collections.abc import Callable

import numpy as np
from scipy.ndimage import maximum_filter, median_filter

from .audio import stft_magnitude
from .config import (
    FAN_VALUE,
    MAX_PEAKS_PER_FRAME,
    PEAK_NEIGHBORHOOD,
    TARGET_ZONE,
)
from .models import AudioFeatures, Fingerprint, Library, MatchResult


def find_peaks(magnitude: np.ndarray) -> list[tuple[int, int]]:
    """Pick prominent local maxima, suppressing weak bins and busy frames."""
    if magnitude.size == 0:
        return []
    # Ignore DC and very high bins; a relative floor adapts to recording gain.
    usable = magnitude[1:]
    peak_level = float(np.max(usable)) if usable.size else 0.0
    # A silent input otherwise makes every zero-valued bin a local maximum.
    if not np.isfinite(peak_level) or peak_level <= np.finfo(np.float32).eps:
        return []
    floor = max(float(np.percentile(usable, 78)), peak_level * 0.025,
                np.finfo(np.float32).eps)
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


def suppress_background_noise(
    magnitude: np.ndarray,
    noise_magnitude: np.ndarray,
    oversubtraction: float = 1.25,
    spectral_floor: float = 0.08,
) -> np.ndarray:
    """Apply power spectral subtraction using a quiet microphone calibration."""
    if magnitude.size == 0 or noise_magnitude.size == 0:
        return magnitude
    if magnitude.shape[0] != noise_magnitude.shape[0]:
        return magnitude
    noise_power = np.median(np.square(noise_magnitude), axis=1, keepdims=True)
    signal_power = np.square(magnitude)
    cleaned_power = np.maximum(
        signal_power - oversubtraction * noise_power,
        spectral_floor * noise_power,
    )
    return np.sqrt(cleaned_power).astype(np.float32, copy=False)


def suppress_transient_noise(magnitude: np.ndarray) -> np.ndarray:
    """Drop short broadband bursts such as claps while retaining tonal notes."""
    if magnitude.size == 0 or magnitude.shape[1] < 3:
        return magnitude

    spectrum = np.maximum(magnitude[1:], np.finfo(np.float32).eps)
    spectral_flatness = np.exp(np.mean(np.log(spectrum), axis=0)) / np.mean(spectrum, axis=0)
    frame_energy = np.sum(np.square(magnitude), axis=0)
    # Compare each frame with its nearby level so a clap is detected even when
    # overall microphone gain changes during a recording.
    local_energy = median_filter(frame_energy, size=41, mode="nearest")
    bursts = (spectral_flatness > 0.16) & (frame_energy > np.maximum(local_energy * 2.5, 1e-12))
    # A clap can span several overlapping STFT windows. Remove a small margin
    # around each detected burst to prevent its tail from creating false hashes.
    bursts = maximum_filter(bursts.astype(np.uint8), size=5, mode="nearest").astype(bool)
    cleaned = magnitude.copy()
    cleaned[:, bursts] = 0
    return cleaned


def extract_fingerprint(
    samples: np.ndarray,
    noise_profile: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
) -> AudioFeatures:
    if progress:
        stage = ("1/4  Removing estimated background noise and brief clap bursts…"
                 if noise_profile is not None and noise_profile.size
                 else "1/4  Preparing the audio for analysis…")
        progress(stage)
    times, frequencies, magnitude = stft_magnitude(samples)
    if noise_profile is not None and noise_profile.size:
        _, _, noise_magnitude = stft_magnitude(noise_profile)
        magnitude = suppress_background_noise(magnitude, noise_magnitude)
        magnitude = suppress_transient_noise(magnitude)
    if progress:
        progress("2/4  Analyzing the cleaned recording…")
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
            # Speaker and microphone responses can shift or hide spectral peaks.
            # Accept nearby frequency bins and a small target-delay variation, then vote once
            # per reference frame so tolerant lookups do not inflate the match count.
            for anchor_shift in (-2, -1, 0, 1, 2):
                for target_shift in (-2, -1, 0, 1, 2):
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
    if not results or results[0]["matches"] <= 0 or results[0]["score"] <= 0:
        return None
    return results[0]
