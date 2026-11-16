# Ringtone Identifier

A local desktop prototype for matching a 10–15 second microphone capture against imported ringtone files. The fingerprint and matching logic are implemented in the project using windowed FFT frames, local spectral peaks, constellation hashes, and time-offset voting. SciPy is used for signal resampling and peak-neighbourhood filtering; no high-level audio-matching package is used.

## Run

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Launch with `python main.py` from this folder.
4. Import WAV, FLAC, OGG, AIFF, or MP3 ringtone files. Use **Record with Noise Sample** to identify a sound from the selected microphone. Stay quiet for the first 1.5 seconds; when the app says the noise sample is ready, start the ringtone. The app then captures 12 seconds. MP3 decoding requires a `soundfile` installation that includes an MP3-enabled libsndfile; the listed minimum version provides a recent bundled libsndfile on supported platforms.

Microphone access and audio-device support depend on the operating system. Imported references and captures are stored locally under `database/` and `recordings/`.

## Code layout

```text
RingtoneIdentifier/
├── main.py                         # app launcher
├── ringtone_identifier/
│   ├── app.py                      # Tk interface, visualizers, recording workflow
│   ├── audio.py                    # file loading, resampling, STFT, waveform envelope
│   ├── config.py                   # paths and DSP parameters
│   ├── fingerprint.py              # peak picking, constellation hashes, offset voting
│   └── library.py                  # local reference index persistence
├── database/
│   ├── ringtones/                  # imported reference audio
│   └── features/                   # generated fingerprint index
└── recordings/                     # saved microphone captures
```

## Interface and metrics

- **Overview:** live and matched-reference waveform and spectrogram displays, candidate, score, matching hash count, and estimated offset. Choose the headset microphone in the input list at the top; entries show their Windows audio backend, and the Windows default input is marked. Use the refresh button after connecting a device.
- Recording checks the selected device's supported sample rate and falls back to its native rate when needed, then resamples the capture to the app's 22,050 Hz analysis rate. A silent capture produces a message to check the selected microphone and Windows microphone privacy access.
- Live identification estimates the per-frequency background power from the quiet calibration sample and applies power spectral subtraction before peak extraction. The companion calibration file is saved next to the capture so saved recordings can be analyzed with the same noise profile.
- The feature-cleaning formula is `P_clean[k,t] = max(P_query[k,t] - 1.25 * P_noise[k], 0.08 * P_noise[k])`, where `P_noise[k]` is the median noise power for frequency bin `k`. Peak hashes are then extracted from `sqrt(P_clean)`. This suppresses steady background noise in the fingerprint features; it does not remove every changing sound, and the displayed waveform remains the original recording.
- Use **Analyze a capture** to rerun a recent saved microphone recording or upload an audio file as the query. Drag across either waveform to select a portion; use **Play selection**, **Stop**, or **Identify selection** to listen to or match that clip.
- **Analysis:** peak overlay and confidence summaries in five-second chunks; spectrograms place time on the horizontal axis and frequency on the vertical axis.
- **Performance:** capture duration versus local fingerprint analysis time for recent attempts.
- The overview segments report matching coverage every three seconds. Scores are prototype ranking metrics, not calibrated probabilities; evaluate the unknown threshold against representative noisy recordings before presenting it as recognition accuracy.

## Tuning notes

`ringtone_identifier/config.py` contains the sample rate, FFT frame and hop sizes, noise-calibration duration, peak-neighbourhood dimensions, peak fan-out, and minimum-match threshold. A larger minimum-match count reduces accidental matches but can reject short or noisy samples. The local JSON index is rebuilt for a track when that filename is imported again.
