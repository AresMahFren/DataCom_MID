"""Audio input and a small, inspectable STFT implementation."""

from pathlib import Path

import numpy as np
import soundfile as sf  # pyright: ignore[reportMissingTypeStubs]  # soundfile ships runtime code without discoverable Pylance stubs.
from scipy.signal import resample_poly

from .config import FRAME_SIZE, HOP_SIZE, SAMPLE_RATE


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Load supported audio as mono float32 at the app's sample rate."""
    samples: np.ndarray
    samples, source_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = prepare_audio(samples, int(source_rate))
    return mono, SAMPLE_RATE


def prepare_audio(samples: np.ndarray, source_rate: int) -> np.ndarray:
    """Downmix and resample file or microphone samples to the fingerprint rate."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2:
        mono = np.asarray(samples.mean(axis=1), dtype=np.float32)
    elif samples.ndim == 1:
        mono = samples
    else:
        raise ValueError("Audio samples must be a one-dimensional signal or a sample-by-channel array.")
    mono = np.nan_to_num(mono, copy=False)
    if mono.size == 0:
        raise ValueError("The selected audio file is empty.")
    if source_rate != SAMPLE_RATE:
        from math import gcd

        divisor = gcd(int(source_rate), SAMPLE_RATE)
        mono = np.asarray(
            resample_poly(mono, SAMPLE_RATE // divisor, source_rate // divisor),
            dtype=np.float32,
        )
    return np.asarray(mono, dtype=np.float32)


def stft_magnitude(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute windowed, overlapping real FFT frames without a matching library."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.size == 0:
        return np.array([]), np.array([]), np.empty((0, 0))
    if samples.size < FRAME_SIZE:
        samples = np.pad(samples, (0, FRAME_SIZE - samples.size))
    starts = np.arange(0, max(1, samples.size - FRAME_SIZE + 1), HOP_SIZE)
    if starts[-1] + FRAME_SIZE < samples.size:
        starts = np.append(starts, starts[-1] + HOP_SIZE)
    frames = np.stack([
        np.pad(samples[s:s + FRAME_SIZE],
               (0, max(0, FRAME_SIZE - len(samples[s:s + FRAME_SIZE]))))
        for s in starts
    ])
    windowed = frames * np.hanning(FRAME_SIZE).astype(np.float32)
    spectrum = np.fft.rfft(windowed, axis=1)
    magnitude = np.abs(spectrum).T
    times = starts / SAMPLE_RATE
    frequencies = np.fft.rfftfreq(FRAME_SIZE, 1 / SAMPLE_RATE)
    return times, frequencies, magnitude


def waveform_envelope(samples: np.ndarray, width: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Return min/max buckets suitable for a compact waveform plot."""
    if not samples.size:
        return np.array([]), np.array([])
    step = max(1, int(np.ceil(samples.size / width)))
    usable = samples[: (samples.size // step) * step]
    if not usable.size:
        usable = samples
        step = samples.size
    chunks = usable.reshape(-1, step)
    return chunks.min(axis=1), chunks.max(axis=1)
