
import json
import time
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import sounddevice as sd
import soundfile as sf

from scipy.signal import butter, sosfiltfilt, stft, istft
from scipy.spatial.distance import cosine


# ============================================================
# CONFIGURATION
# ============================================================

APP_NAME = "Ringtone Identifier"

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "database"
RINGTONE_DIR = DB_DIR / "ringtones"
FEATURE_DIR = DB_DIR / "features"
RECORDING_DIR = BASE_DIR / "recordings"

for folder in (RINGTONE_DIR, FEATURE_DIR, RECORDING_DIR):
    folder.mkdir(parents=True, exist_ok=True)

DB_FILE = FEATURE_DIR / "ringtone_features.json"

SAMPLE_RATE = 44100
CHANNELS = 1

# Audio analysis settings
FRAME_SIZE = 4096
HOP_SIZE = 1024

# Pitch detection range: approximately C3 to C7
MIN_FREQ = 130.0
MAX_FREQ = 2100.0

# Frequency range used by the initial band-pass filter
FILTER_LOW = 100.0
FILTER_HIGH = 4000.0

# Tune this after experiments with your ringtone collection.
UNKNOWN_THRESHOLD = 0.62

# Duration of noise calibration and ringtone capture
NOISE_SECONDS = 1.5
RECORD_SECONDS = 8.0


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(path):
    """Load an audio file as mono floating-point samples."""

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = np.mean(audio, axis=1)

    if sr != SAMPLE_RATE:
        import librosa

        audio = librosa.resample(
            audio,
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

    audio = np.asarray(audio, dtype=np.float32)

    if len(audio) == 0:
        raise ValueError("Audio file is empty.")

    return audio, SAMPLE_RATE


def normalize_audio(audio):
    """Prevent extremely quiet recordings from being ignored."""

    audio = np.asarray(audio, dtype=np.float32)

    peak = np.max(np.abs(audio)) if len(audio) else 0.0

    if peak > 1e-8:
        audio = audio / peak

    return audio


# ============================================================
# DIGITAL FILTERING
# ============================================================

def bandpass_filter(audio, sr=SAMPLE_RATE):
    """
    Keep a broad range of frequencies that may contain
    useful musical information.
    """

    nyquist = sr / 2.0

    low = max(1.0, FILTER_LOW)
    high = min(FILTER_HIGH, nyquist * 0.95)

    if low >= high:
        return audio

    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=sr,
        output="sos"
    )

    if len(audio) < 30:
        return audio

    return sosfiltfilt(sos, audio).astype(np.float32)


# ============================================================
# SPECTRAL NOISE REDUCTION
# ============================================================

def spectral_gate(audio, noise_audio=None, sr=SAMPLE_RATE):
    """
    Basic spectral gating.

    noise_audio:
        A separate recording of background noise only.

    If no noise profile is supplied, use a conservative
    estimate from the quietest frames of the input.

    This is a simple educational implementation, not
    professional-grade speech separation.
    """

    audio = np.asarray(audio, dtype=np.float32)

    if len(audio) < FRAME_SIZE:
        return audio

    _, _, Z = stft(
        audio,
        fs=sr,
        nperseg=FRAME_SIZE,
        noverlap=FRAME_SIZE - HOP_SIZE,
        boundary="zeros"
    )

    magnitude = np.abs(Z)
    phase = np.angle(Z)

    if noise_audio is not None and len(noise_audio) >= FRAME_SIZE:
        _, _, noise_Z = stft(
            np.asarray(noise_audio, dtype=np.float32),
            fs=sr,
            nperseg=FRAME_SIZE,
            noverlap=FRAME_SIZE - HOP_SIZE,
            boundary="zeros"
        )

        noise_mag = np.abs(noise_Z)
        noise_profile = np.mean(noise_mag, axis=1, keepdims=True)

    else:
        # Estimate a noise profile from low-energy frames.
        frame_energy = np.mean(magnitude ** 2, axis=0)

        count = max(1, int(len(frame_energy) * 0.20))
        quiet_indices = np.argsort(frame_energy)[:count]

        noise_profile = np.mean(
            magnitude[:, quiet_indices],
            axis=1,
            keepdims=True
        )

    # Attenuate components near the estimated noise floor.
    # A gain floor prevents complete removal of all content.
    threshold = noise_profile * 1.8

    gain = np.ones_like(magnitude)

    mask = magnitude < threshold

    gain[mask] = (
        magnitude[mask] /
        np.maximum(threshold[mask], 1e-8)
    )

    gain = np.clip(gain, 0.12, 1.0)

    cleaned_Z = magnitude * gain * np.exp(1j * phase)

    _, cleaned = istft(
        cleaned_Z,
        fs=sr,
        nperseg=FRAME_SIZE,
        noverlap=FRAME_SIZE - HOP_SIZE,
        input_onesided=True,
        boundary=True
    )

    cleaned = cleaned[:len(audio)]

    if len(cleaned) < len(audio):
        cleaned = np.pad(
            cleaned,
            (0, len(audio) - len(cleaned))
        )

    return cleaned.astype(np.float32)


# ============================================================
# PITCH DETECTION
# ============================================================

def hz_to_note(freq):
    """Convert frequency in Hz to a musical note name."""

    if freq <= 0:
        return None

    midi = int(round(69 + 12 * np.log2(freq / 440.0)))

    note_names = [
        "C", "C#", "D", "D#", "E", "F",
        "F#", "G", "G#", "A", "A#", "B"
    ]

    name = note_names[midi % 12]
    octave = midi // 12 - 1

    return f"{name}{octave}"


def hz_to_midi(freq):
    if freq <= 0:
        return None

    return 69 + 12 * np.log2(freq / 440.0)


def detect_pitch(frame, sr=SAMPLE_RATE):
    """
    Estimate a dominant pitch using autocorrelation.

    This works best for monophonic or clearly dominant
    musical notes. It can make errors with chords,
    percussion, speech, and strong harmonics.
    """

    frame = np.asarray(frame, dtype=np.float32)

    if len(frame) < 100:
        return None

    frame = frame - np.mean(frame)

    peak = np.max(np.abs(frame))

    if peak < 1e-5:
        return None

    frame = frame / peak

    # Window reduces edge effects.
    frame = frame * np.hanning(len(frame))

    corr = np.correlate(frame, frame, mode="full")
    corr = corr[len(corr) // 2:]

    if corr[0] <= 1e-8:
        return None

    corr = corr / corr[0]

    min_lag = int(sr / MAX_FREQ)
    max_lag = min(int(sr / MIN_FREQ), len(corr) - 1)

    if min_lag >= max_lag:
        return None

    region = corr[min_lag:max_lag + 1]

    lag = np.argmax(region) + min_lag

    # Parabolic interpolation for a more precise lag.
    if 1 <= lag < len(corr) - 1:
        left = corr[lag - 1]
        center = corr[lag]
        right = corr[lag + 1]

        denominator = left - 2 * center + right

        if abs(denominator) > 1e-8:
            offset = 0.5 * (left - right) / denominator
            lag = lag + offset

    freq = sr / lag

    if MIN_FREQ <= freq <= MAX_FREQ:
        return float(freq)

    return None


def extract_pitch_sequence(audio, sr=SAMPLE_RATE):
    """
    Extract note events from overlapping audio frames.

    Adjacent frames that produce the same note are merged.
    Very short events are removed.
    """

    audio = np.asarray(audio, dtype=np.float32)

    if len(audio) < FRAME_SIZE:
        return []

    notes = []

    for start in range(0, len(audio) - FRAME_SIZE + 1, HOP_SIZE):
        frame = audio[start:start + FRAME_SIZE]

        # Ignore near-silent frames.
        rms = np.sqrt(np.mean(frame ** 2))

        if rms < 0.008:
            detected = None
        else:
            freq = detect_pitch(frame, sr)
            detected = hz_to_note(freq) if freq else None

        time_sec = start / sr

        if detected is None:
            continue

        # Merge repeated detections of the same note.
        if notes and notes[-1]["note"] == detected:
            notes[-1]["end"] = time_sec + FRAME_SIZE / sr
        else:
            notes.append({
                "note": detected,
                "start": time_sec,
                "end": time_sec + FRAME_SIZE / sr
            })

    # Remove very short note events.
    filtered = []

    for item in notes:
        duration = item["end"] - item["start"]

        if duration >= 0.07:
            filtered.append(item)

    return filtered


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(audio):
    """
    Create a pitch sequence and a chroma summary.

    The note sequence is used for interpretable matching.
    Chroma is included as an additional summary feature.
    """

    audio = normalize_audio(audio)

    filtered = bandpass_filter(audio)

    cleaned = spectral_gate(filtered)

    events = extract_pitch_sequence(cleaned)

    note_sequence = [event["note"] for event in events]

    # Remove consecutive duplicate notes.
    compact = []

    for note in note_sequence:
        if not compact or compact[-1] != note:
            compact.append(note)

    return {
        "notes": compact,
        "events": events,
        "duration": len(audio) / SAMPLE_RATE
    }


# ============================================================
# MELODY MATCHING
# ============================================================

def edit_distance(a, b):
    """Levenshtein edit distance between note sequences."""

    if not a:
        return len(b)

    if not b:
        return len(a)

    dp = list(range(len(b) + 1))

    for i, x in enumerate(a, start=1):
        new_dp = [i]

        for j, y in enumerate(b, start=1):
            cost = 0 if x == y else 1

            new_dp.append(
                min(
                    new_dp[-1] + 1,
                    dp[j] + 1,
                    dp[j - 1] + cost
                )
            )

        dp = new_dp

    return dp[-1]


def normalized_note_similarity(a, b):
    """
    Return a similarity from 0 to 1.

    1.0 means identical note sequences.
    0.0 means maximally different under this metric.
    """

    if not a or not b:
        return 0.0

    distance = edit_distance(a, b)

    denominator = max(len(a), len(b), 1)

    return max(0.0, 1.0 - distance / denominator)


def compare_ringtone(query_notes, reference_notes):
    """
    Compare note sequences.

    The query may be a short sample from the reference.
    Compare it with possible reference windows.
    """

    if not query_notes or not reference_notes:
        return 0.0

    best = 0.0

    # Try different reference windows so a short sample
    # can match a portion of a longer ringtone.
    window_size = len(query_notes)

    if len(reference_notes) <= window_size:
        return normalized_note_similarity(
            query_notes,
            reference_notes
        )

    for start in range(
        0,
        len(reference_notes) - window_size + 1
    ):
        window = reference_notes[
            start:start + window_size
        ]

        score = normalized_note_similarity(
            query_notes,
            window
        )

        best = max(best, score)

    return best


# ============================================================
# DATABASE
# ============================================================

def load_database():
    if not DB_FILE.exists():
        return {}

    try:
        with open(DB_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_database(database):
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(database, f, indent=2)


def add_reference(path):
    audio, _ = load_audio(path)
    features = extract_features(audio)

    if len(features["notes"]) < 3:
        raise ValueError(
            "Not enough clear notes were detected. "
            "Try a longer or clearer ringtone recording."
        )

    database = load_database()

    name = Path(path).stem

    database[name] = {
        "path": str(path),
        "notes": features["notes"],
        "duration": features["duration"]
    }

    save_database(database)

    return features


def identify_ringtone(query_notes):
    database = load_database()

    if not database:
        return None, 0.0

    best_name = None
    best_score = 0.0

    for name, data in database.items():
        reference_notes = data.get("notes", [])

        score = compare_ringtone(
            query_notes,
            reference_notes
        )

        if score > best_score:
            best_score = score
            best_name = name

    if best_score < UNKNOWN_THRESHOLD:
        return None, best_score

    return best_name, best_score


# ============================================================
# MICROPHONE RECORDING
# ============================================================

def record_audio(device_id, duration):
    """
    Record mono audio from the selected input device.
    """

    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        device=device_id
    )

    sd.wait()

    return audio.flatten()


# ============================================================
# GRAPHICAL USER INTERFACE
# ============================================================

class RingtoneIdentifierApp:

    def __init__(self, root):
        self.root = root
        self.root.title(APP_NAME)
        self.root.geometry("820x680")
        self.root.minsize(700, 600)

        self.noise_profile = None
        self.recording = False

        self.build_ui()
        self.refresh_microphones()
        self.refresh_database_list()

    def build_ui(self):
        main = ttk.Frame(self.root, padding=14)
        main.pack(fill="both", expand=True)

        title = ttk.Label(
            main,
            text="Ringtone Identifier",
            font=("Segoe UI", 20, "bold")
        )
        title.pack(anchor="w")

        subtitle = ttk.Label(
            main,
            text=(
                "Noise reduction • Pitch detection • "
                "Melody matching"
            )
        )
        subtitle.pack(anchor="w", pady=(0, 12))

        # ---------------- Microphone selection ----------------

        mic_frame = ttk.LabelFrame(
            main,
            text="Microphone",
            padding=10
        )
        mic_frame.pack(fill="x", pady=5)

        self.mic_combo = ttk.Combobox(
            mic_frame,
            state="readonly"
        )
        self.mic_combo.pack(
            side="left",
            fill="x",
            expand=True
        )

        ttk.Button(
            mic_frame,
            text="Refresh",
            command=self.refresh_microphones
        ).pack(side="left", padx=6)

        # ---------------- Noise calibration ----------------

        noise_frame = ttk.LabelFrame(
            main,
            text="Noise calibration",
            padding=10
        )
        noise_frame.pack(fill="x", pady=5)

        ttk.Label(
            noise_frame,
            text=(
                "Keep the ringtone silent during calibration. "
                "Record background noise first."
            )
        ).pack(anchor="w")

        ttk.Button(
            noise_frame,
            text=f"Record {NOISE_SECONDS:.1f}s Background Noise",
            command=self.calibrate_noise
        ).pack(anchor="w", pady=6)

        self.noise_status = ttk.Label(
            noise_frame,
            text="Noise profile: not recorded"
        )
        self.noise_status.pack(anchor="w")

        # ---------------- Recognition ----------------

        detect_frame = ttk.LabelFrame(
            main,
            text="Live ringtone detection",
            padding=10
        )
        detect_frame.pack(fill="x", pady=5)

        ttk.Label(
            detect_frame,
            text=(
                f"Press Start, then play your phone ringtone. "
                f"Recording duration: {RECORD_SECONDS:.1f}s"
            )
        ).pack(anchor="w")

        button_row = ttk.Frame(detect_frame)
        button_row.pack(anchor="w", pady=8)

        self.start_button = ttk.Button(
            button_row,
            text="Start Listening",
            command=self.start_detection
        )
        self.start_button.pack(side="left", padx=(0, 6))

        self.status_label = ttk.Label(
            detect_frame,
            text="Status: Ready"
        )
        self.status_label.pack(anchor="w", pady=4)

        # ---------------- Results ----------------

        result_frame = ttk.LabelFrame(
            main,
            text="Identification result",
            padding=10
        )
        result_frame.pack(fill="x", pady=5)

        self.result_name = ttk.Label(
            result_frame,
            text="No ringtone detected yet",
            font=("Segoe UI", 16, "bold")
        )
        self.result_name.pack(anchor="w")

        self.result_score = ttk.Label(
            result_frame,
            text="Match similarity: --"
        )
        self.result_score.pack(anchor="w", pady=4)

        self.result_notes = ttk.Label(
            result_frame,
            text="Detected notes: --",
            wraplength=740
        )
        self.result_notes.pack(anchor="w", pady=4)

        # ---------------- Database ----------------

        db_frame = ttk.LabelFrame(
            main,
            text="Ringtone library",
            padding=10
        )
        db_frame.pack(fill="both", expand=True, pady=5)

        db_buttons = ttk.Frame(db_frame)
        db_buttons.pack(fill="x")

        ttk.Button(
            db_buttons,
            text="Add Ringtone File",
            command=self.add_ringtone
        ).pack(side="left")

        ttk.Button(
            db_buttons,
            text="Refresh Library",
            command=self.refresh_database_list
        ).pack(side="left", padx=6)

        self.library_list = tk.Listbox(
            db_frame,
            height=7
        )
        self.library_list.pack(
            fill="both",
            expand=True,
            pady=(8, 0)
        )

        footer = ttk.Label(
            main,
            text=(
                "Prototype: results depend on audio quality, "
                "noise, and the reference database."
            ),
            foreground="gray"
        )
        footer.pack(anchor="w", pady=(8, 0))

    # ========================================================
    # MICROPHONE FUNCTIONS
    # ========================================================

    def refresh_microphones(self):
        try:
            devices = sd.query_devices()

            self.input_devices = []

            for index, device in enumerate(devices):
                if device["max_input_channels"] > 0:
                    label = (
                        f'{index}: {device["name"]} '
                        f'(inputs: {device["max_input_channels"]})'
                    )

                    self.input_devices.append(
                        (index, label)
                    )

            labels = [
                item[1] for item in self.input_devices
            ]

            self.mic_combo["values"] = labels

            if labels:
                self.mic_combo.current(0)

            else:
                self.mic_combo.set("No input microphones found")

        except Exception as e:
            messagebox.showerror(
                "Microphone Error",
                str(e)
            )

    def selected_device_id(self):
        selected = self.mic_combo.current()

        if selected < 0 or not self.input_devices:
            raise ValueError(
                "Please select an input microphone."
            )

        return self.input_devices[selected][0]

    # ========================================================
    # NOISE CALIBRATION
    # ========================================================

    def calibrate_noise(self):
        if self.recording:
            return

        try:
            device_id = self.selected_device_id()
        except Exception as e:
            messagebox.showerror("Input Error", str(e))
            return

        self.recording = True

        self.status_label.config(
            text="Status: Recording background noise..."
        )

        threading.Thread(
            target=self._calibrate_worker,
            args=(device_id,),
            daemon=True
        ).start()

    def _calibrate_worker(self, device_id):
        try:
            noise = record_audio(
                device_id,
                NOISE_SECONDS
            )

            self.noise_profile = noise

            self.root.after(
                0,
                lambda: self.noise_status.config(
                    text="Noise profile: recorded"
                )
            )

            self.root.after(
                0,
                lambda: self.status_label.config(
                    text="Status: Noise calibration complete"
                )
            )

        except Exception as e:
            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "Recording Error",
                    str(e)
                )
            )

        finally:
            self.recording = False

    # ========================================================
    # LIVE DETECTION
    # ========================================================

    def start_detection(self):
        if self.recording:
            return

        try:
            device_id = self.selected_device_id()
        except Exception as e:
            messagebox.showerror("Input Error", str(e))
            return

        self.recording = True
        self.start_button.config(state="disabled")

        self.status_label.config(
            text="Status: Recording ringtone..."
        )

        threading.Thread(
            target=self._detection_worker,
            args=(device_id,),
            daemon=True
        ).start()

    def _detection_worker(self, device_id):
        try:
            audio = record_audio(
                device_id,
                RECORD_SECONDS
            )

            # Save the original recording.
            filename = (
                f"recording_{int(time.time())}.wav"
            )

            recording_path = RECORDING_DIR / filename

            sf.write(
                recording_path,
                audio,
                SAMPLE_RATE
            )

            # Process the recording.
            filtered = bandpass_filter(audio)

            cleaned = spectral_gate(
                filtered,
                self.noise_profile
            )

            features = extract_features(cleaned)

            notes = features["notes"]

            name, score = identify_ringtone(notes)

            if name is None:
                result_text = "Unknown ringtone"
            else:
                result_text = name

            notes_text = (
                ", ".join(notes)
                if notes
                else "No clear notes detected"
            )

            self.root.after(
                0,
                lambda: self.result_name.config(
                    text=result_text
                )
            )

            self.root.after(
                0,
                lambda: self.result_score.config(
                    text=(
                        f"Match similarity: "
                        f"{score * 100:.1f}%"
                    )
                )
            )

            self.root.after(
                0,
                lambda: self.result_notes.config(
                    text=f"Detected notes: {notes_text}"
                )
            )

            self.root.after(
                0,
                lambda: self.status_label.config(
                    text=(
                        f"Status: Complete — saved "
                        f"{filename}"
                    )
                )
            )

        except Exception as e:
            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "Detection Error",
                    str(e)
                )
            )

            self.root.after(
                0,
                lambda: self.status_label.config(
                    text="Status: Error"
                )
            )

        finally:
            self.recording = False

            self.root.after(
                0,
                lambda: self.start_button.config(
                    state="normal"
                )
            )

    # ========================================================
    # REFERENCE LIBRARY
    # ========================================================

    def add_ringtone(self):
        path = filedialog.askopenfilename(
            title="Select a ringtone audio file",
            filetypes=[
                (
                    "Audio files",
                    "*.wav *.flac *.ogg *.aiff"
                ),
                ("All files", "*.*")
            ]
        )

        if not path:
            return

        try:
            features = add_reference(path)

            messagebox.showinfo(
                "Ringtone Added",
                (
                    "Reference added successfully.\n\n"
                    f"Detected notes: "
                    f"{', '.join(features['notes'])}"
                )
            )

            self.refresh_database_list()

        except Exception as e:
            messagebox.showerror(
                "Could Not Add Ringtone",
                str(e)
            )

    def refresh_database_list(self):
        self.library_list.delete(0, tk.END)

        database = load_database()

        if not database:
            self.library_list.insert(
                tk.END,
                "No reference ringtones added yet."
            )
            return

        for name, data in database.items():
            notes = data.get("notes", [])

            self.library_list.insert(
                tk.END,
                f"{name} — {len(notes)} note events"
            )


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

def main():
    root = tk.Tk()

    app = RingtoneIdentifierApp(root)

    root.mainloop()


if __name__ == "__main__":
    main()