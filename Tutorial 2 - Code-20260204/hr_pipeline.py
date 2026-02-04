"""
Non-contact heart rate pipeline (Poh et al. / ECAM LaSalle).
Blind source separation (ICA) on RGB face ROI to extract cardiac pulse from video.
"""
import numpy as np
from sklearn.decomposition import FastICA


# Default frequency range for heart rate: [0.75, 4] Hz => [45, 240] BPM (paper)
HR_FREQ_MIN_HZ = 0.75
HR_FREQ_MAX_HZ = 4.0
# Artifact rejection: max allowed change between successive BPM estimates (paper: 12 bpm)
BPM_CHANGE_THRESHOLD = 12


def determine_avg_std(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Temporal mean and std of R, G, B channels. rgb shape: (N, 3)."""
    avg_rgb = np.mean(rgb, axis=0)
    std_rgb = np.std(rgb, axis=0)
    # Avoid division by zero
    std_rgb[std_rgb < 1e-8] = 1.0
    return avg_rgb, std_rgb


def normalize_signals(rgb: np.ndarray, avg_rgb: np.ndarray, std_rgb: np.ndarray) -> np.ndarray:
    """Normalize RGB traces to zero mean, unit variance per channel."""
    return (rgb - avg_rgb) / std_rgb


def ica_separate(
    rgb_norm: np.ndarray,
    fs: float,
    use_component_index: int | None = None,
) -> np.ndarray:
    """
    Apply ICA to normalized RGB (N x 3) and return the pulse-like source.
    use_component_index: if set (0,1,2), return that component; else pick by max power in HR band.
    """
    ica = FastICA(n_components=3, whiten="arbitrary-variance", random_state=0, max_iter=500)
    S = ica.fit_transform(rgb_norm)  # (N, 3)
    if use_component_index is not None:
        return S[:, use_component_index]
    return _select_best_component(S, fs)


def _select_best_component(components: np.ndarray, fs: float) -> np.ndarray:
    """Return the component with highest power in [HR_FREQ_MIN_HZ, HR_FREQ_MAX_HZ]."""
    n = components.shape[0]
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    mask = (freqs >= HR_FREQ_MIN_HZ) & (freqs <= HR_FREQ_MAX_HZ)
    if not np.any(mask):
        return components[:, 1]  # fallback to second component
    best_idx = 0
    best_power = 0.0
    for k in range(3):
        y = np.fft.rfft(components[:, k])
        power = np.sum(np.abs(y[mask]) ** 2)
        if power > best_power:
            best_power = power
            best_idx = k
    return components[:, best_idx]


def compute_power_spectrum(signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns (freqs_Hz, power) for single-sided FFT; power = |FFT|^2 / n."""
    n = len(signal)
    y = np.fft.rfft(signal, n=n)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    power = (np.abs(y) ** 2) / n
    return freqs, power


def find_peak_bpm(
    freqs: np.ndarray,
    power: np.ndarray,
    fs: float,
    prev_bpm: float | None = None,
) -> float:
    """
    Find peak frequency in [HR_FREQ_MIN_HZ, HR_FREQ_MAX_HZ] and return BPM.
    If prev_bpm is set and the peak would change BPM by more than BPM_CHANGE_THRESHOLD,
    search for next highest peak that satisfies the constraint (artifact rejection).
    """
    mask = (freqs >= HR_FREQ_MIN_HZ) & (freqs <= HR_FREQ_MAX_HZ)
    if not np.any(mask):
        return 0.0
    f_masked = freqs[mask]
    p_masked = power[mask]
    # Sort by power descending
    order = np.argsort(p_masked)[::-1]
    for idx in order:
        freq_hz = f_masked[idx]
        bpm = freq_hz * 60.0
        if prev_bpm is None:
            return bpm
        if abs(bpm - prev_bpm) <= BPM_CHANGE_THRESHOLD:
            return bpm
    # No peak within threshold: keep previous
    return prev_bpm if prev_bpm is not None else float(f_masked[order[0]]) * 60.0


def process_buffer_to_bpm(
    rgb: np.ndarray,
    fs: float,
    prev_bpm: float | None = None,
    use_green_only: bool = False,
) -> float:
    """
    Full pipeline: normalize -> ICA (or green) -> FFT -> peak -> BPM.
    rgb: (N, 3) R,G,B temporal traces.
    """
    if rgb.shape[0] < 10:
        return 0.0
    avg_rgb, std_rgb = determine_avg_std(rgb)
    rgb_norm = normalize_signals(rgb, avg_rgb, std_rgb)
    if use_green_only:
        signal = rgb_norm[:, 1]  # green
    else:
        signal = ica_separate(rgb_norm, fs)
    freqs, power = compute_power_spectrum(signal, fs)
    return find_peak_bpm(freqs, power, fs, prev_bpm=prev_bpm)
