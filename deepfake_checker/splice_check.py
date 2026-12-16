"""
Splice detection for audio: looks for signs that a recording was cut up and
joined back together, or had pieces swapped in.

This part uses signal analysis rather than a trained AI model. It looks for:
  1. Background noise that jumps up or down suddenly (different room or mic)
  2. A sudden change in the recording's "tone", meaning its spectral shape
  3. Clicks, the tiny jumps in the waveform left at a cut
  4. Stretches of perfect digital silence inserted mid-recording
  5. Some pieces sounding AI-made while others sound real (partial deepfake)

Each clue gives a 0-1 strength. They're combined into one splice likelihood.
Needs only numpy and scipy.
"""

import numpy as np
from scipy.ndimage import median_filter

FPS = 50          # analysis frames per second (20 ms hop)
N_FFT = 1024
N_BANDS = 24

# How much each clue counts towards the final splice likelihood (0-1).
WEIGHTS = {"noise": 0.9, "tone": 0.6, "clicks": 0.7, "gaps": 0.6, "mixed": 0.9}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def mmss(seconds):
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


def _frame_features(audio, sr):
    """Loudness (dB) and spectral shape for each 20 ms frame."""
    hop = sr // FPS
    padded = np.pad(audio.astype(np.float32), (N_FFT // 2, N_FFT // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::hop]
    window = np.hanning(N_FFT).astype(np.float32)

    freqs = np.fft.rfftfreq(N_FFT, 1 / sr)
    edges = np.geomspace(100, min(7500, sr / 2 - 1), N_BANDS + 1)
    band_of = np.digitize(freqs, edges) - 1          # -1 / N_BANDS = outside

    db = np.empty(len(frames), np.float32)
    shape = np.empty((len(frames), N_BANDS), np.float32)
    for start in range(0, len(frames), 2000):        # batches keep memory low
        f = frames[start:start + 2000]
        db[start:start + len(f)] = 10 * np.log10(np.mean(f ** 2, axis=1) + 1e-10)
        power = np.abs(np.fft.rfft(f * window, axis=1)) ** 2
        bands = np.stack([power[:, band_of == b].sum(1) for b in range(N_BANDS)], 1)
        logb = np.log10(bands + 1e-10)
        shape[start:start + len(f)] = logb - logb.mean(1, keepdims=True)
    return np.maximum(db, -90), shape


def _noise_and_tone(db, shape):
    """Compare the 3 s before and after each point in the recording."""
    n = len(db)
    side = min(3 * FPS, n // 2)
    centres = list(range(side, n - side + 1, FPS // 2))   # every 0.5 s
    if n < 4 * FPS or not centres:
        return (0.0, None), (0.0, None)

    best_noise = (0.0, 0.0, 0)     # (sustained shift, raw shift, frame)
    dists = []
    for c in centres:
        left, right = db[c - side:c], db[c:c + side]
        fl, fr = np.percentile(left, 10), np.percentile(right, 10)
        h = side // 2
        wobble = max(abs(np.percentile(left[:h], 10) - np.percentile(left[h:], 10)),
                     abs(np.percentile(right[:h], 10) - np.percentile(right[h:], 10)))
        sustained = abs(fl - fr) - wobble
        if sustained > best_noise[0]:
            best_noise = (sustained, abs(fl - fr), c)
        dists.append(np.linalg.norm(shape[c - side:c].mean(0) - shape[c:c + side].mean(0)))

    noise_p = float(_sigmoid((best_noise[0] - 6) / 1.5)) if best_noise[0] > 0 else 0.0
    noise = (noise_p, f"background noise jumps by {best_noise[1]:.0f} dB at "
                      f"{mmss(best_noise[2] / FPS)}")

    tone = (0.0, None)
    if len(dists) >= 8:
        d = np.array(dists)
        spread = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-3
        z = (d - np.median(d)) / spread
        i = int(np.argmax(z))
        tone = (float(_sigmoid(z[i] - 6)),
                f"recording tone changes suddenly at {mmss(centres[i] / FPS)}")
    return noise, tone


def _clicks(audio, sr):
    """Isolated spikes in the waveform's slope, typical of a hard cut."""
    d = np.abs(np.diff(audio))
    w = sr // 200                                     # 5 ms blocks
    m = len(d) // w
    if m < 50:
        return 0.0, None
    blocks = d[:m * w].reshape(m, w)
    peak = blocks.max(1)
    level = np.sqrt((blocks ** 2).mean(1))
    bg = np.maximum(median_filter(level, size=41), 1e-4)
    # A cut is a one-off spike. Voices make a regular train of smaller spikes,
    # so the blocks 10-25 ms either side must be much quieter than this one.
    padded = np.pad(peak, 5, constant_values=np.inf)
    nearby = np.max([padded[5 + k:5 + k + m] for k in (-5, -4, -3, -2, 2, 3, 4, 5)], 0)
    hit = (peak > 0.05) & (peak > 15 * bg) & (nearby < peak / 4)
    idx = np.flatnonzero(hit)
    if len(idx) == 0:
        return 0.0, None
    idx = idx[np.concatenate([[True], np.diff(idx) > 10])]   # merge within 50 ms
    times = ", ".join(mmss(i * w / sr) for i in idx[:5])
    more = "..." if len(idx) > 5 else ""
    return (float(1 - np.exp(-0.6 * len(idx))),
            f"{len(idx)} click(s) like a cut at {times}{more}")


def _silent_gaps(audio, sr):
    """Runs of perfect digital silence in the middle of a recording."""
    silent = np.abs(audio) < 1e-5
    edges = np.diff(np.concatenate([[0], silent.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    margin = int(0.25 * sr)
    gaps = [s for s, e in zip(starts, ends)
            if e - s >= 0.1 * sr and s > margin and e < len(audio) - margin]
    if not gaps:
        return 0.0, None
    times = ", ".join(mmss(s / sr) for s in gaps[:5])
    return (float(1 - np.exp(-1.0 * len(gaps))),
            f"{len(gaps)} stretch(es) of dead digital silence at {times}")


def _mixed(chunk_scores, chunk_seconds):
    """Some pieces sound AI-made and others sound real."""
    s = np.asarray(chunk_scores, float)
    if len(s) < 2:
        return 0.0, None
    swing = s.max() - s.min()
    p = float(np.clip((swing - 0.4) / 0.5, 0, 1))
    i = int(np.argmax(s))
    return p, (f"one piece sounds AI-made ({s[i]:.0%} at {mmss(i * chunk_seconds)}) "
               f"while another sounds real ({s.min():.0%})")


def splice_likelihood(audio, sr, chunk_scores=(), chunk_seconds=4):
    """Return (likelihood 0-1, list of clue descriptions, strongest first)."""
    audio = np.asarray(audio, np.float32)
    db, shape = _frame_features(audio, sr)
    noise, tone = _noise_and_tone(db, shape)
    clues = {
        "noise": noise,
        "tone": tone,
        "clicks": _clicks(audio, sr),
        "gaps": _silent_gaps(audio, sr),
        "mixed": _mixed(chunk_scores, chunk_seconds),
    }
    not_spliced = 1.0
    for name, (p, _) in clues.items():
        not_spliced *= 1 - WEIGHTS[name] * p
    found = sorted(((p, text) for p, text in clues.values() if text and p >= 0.25),
                   reverse=True)
    return 1 - not_spliced, [text for _, text in found]
