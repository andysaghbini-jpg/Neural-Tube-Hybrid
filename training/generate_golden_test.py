import argparse
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
import torch

from train_tube_gru import ConditionedTubeGRU, compute_envelopes

FS = 48000


def _biquad_lpf(fc: float, fs: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * fc / fs
    c, s = math.cos(w0), math.sin(w0)
    alpha = s / (2.0 * q)
    a0 = 1.0 + alpha
    b = np.array([(1.0 - c) * 0.5, 1.0 - c, (1.0 - c) * 0.5], dtype=np.float64) / a0
    a = np.array([1.0, -2.0 * c / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return b, a


def _biquad_hpf(fc: float, fs: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * fc / fs
    c, s = math.cos(w0), math.sin(w0)
    alpha = s / (2.0 * q)
    a0 = 1.0 + alpha
    b = np.array([(1.0 + c) * 0.5, -(1.0 + c), (1.0 + c) * 0.5], dtype=np.float64) / a0
    a = np.array([1.0, -2.0 * c / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return b, a


def _biquad_peak(fc: float, fs: float, gain_db: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / fs
    c, s = math.cos(w0), math.sin(w0)
    alpha = s / (2.0 * q)
    a0 = 1.0 + alpha / A
    b = np.array([1.0 + alpha * A, -2.0 * c, 1.0 - alpha * A], dtype=np.float64) / a0
    a = np.array([1.0, -2.0 * c / a0, (1.0 - alpha / A) / a0], dtype=np.float64)
    return b, a


def generate_default_cabinet_ir(
    out_path: Path, fs: int = FS, num_samples: int = 1920, force: bool = False
) -> None:
    """Synthesizes a 40 ms (1920-sample) unity-gain 4x12 guitar cabinet IR at 48 kHz."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        print(f"Keeping existing cabinet IR at {out_path}")
        return

    ir = np.zeros(num_samples, dtype=np.float64)
    ir[0] = 1.0

    # Minimum-phase 4x12 guitar cabinet EQ curve (Celestion V30 / 1960A inspired):
    # - 2nd-order HPF @ 85 Hz (tight low-end roll-off)
    # - 4th-order Butterworth LPF @ 5.2 kHz (speaker cone roll-off)
    # - Controlled box thump (+2.8 dB @ 115 Hz), mid clarity scoop (-2.5 dB @ 420 Hz),
    #   cone presence bite (+3.2 dB @ 2.3 kHz), and breakup fizz dip (-3.5 dB @ 4.1 kHz).
    stages = [
        _biquad_hpf(85.0, float(fs), 0.70710678),
        _biquad_lpf(5200.0, float(fs), 0.54119610),
        _biquad_lpf(5200.0, float(fs), 1.30656296),
        _biquad_peak(115.0, float(fs), +2.8, 1.6),
        _biquad_peak(420.0, float(fs), -2.5, 1.0),
        _biquad_peak(2300.0, float(fs), +3.2, 1.7),
        _biquad_peak(4100.0, float(fs), -3.5, 2.5),
    ]
    for b, a in stages:
        ir = signal.lfilter(b, a, ir)

    # Subtle short cabinet/mic early reflections for woody 4x12 body without comb notches
    base = ir.copy()
    for delay_ms, tap_gain in ((0.45, 0.06), (1.15, -0.04), (2.30, 0.025), (4.10, -0.015)):
        delay_smp = int(round(delay_ms * 0.001 * fs))
        if delay_smp < num_samples:
            ir[delay_smp:] += tap_gain * base[:-delay_smp]

    # Smooth cosine tail fade-out so the IR terminates cleanly at zero
    fade_len = 128
    fade = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_len, dtype=np.float64) / fade_len))
    ir[-fade_len:] *= fade

    # Normalize to unity RMS spectral gain across the guitar passband (150 Hz - 3500 Hz)
    # so toggling CAB 4x12 ON/OFF maintains matched perceived loudness with no weak volume drop
    n_fft = max(8192, num_samples * 4)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    spec = np.abs(np.fft.rfft(ir, n=n_fft))
    passband = (freqs >= 150.0) & (freqs <= 3500.0)
    rms_band_gain = float(np.sqrt(np.mean(spec[passband] ** 2)))
    ir = (ir / max(rms_band_gain, 1e-9)).astype(np.float32)

    sf.write(out_path, ir, fs, subtype="FLOAT")
    print(f"Generated unity-gain 4x12 cabinet IR at {out_path} ({num_samples} samples)")


def generate_golden_parity_wavs(weights_path: Path, out_dir: Path, fs: int = FS) -> None:
    """Runs a 1-second logarithmic chirp through the exported JSON weights for C++ parity tests."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load exact JSON weights back into PyTorch to verify the export round-trip
    with open(weights_path, "r", encoding="utf-8") as f:
        raw_state = json.load(f)

    model = ConditionedTubeGRU(input_size=4, hidden_size=16)
    model.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in raw_state.items()})
    model.eval()

    # 1-second dynamic logarithmic chirp (100 Hz -> 6000 Hz)
    t = np.arange(fs, dtype=np.float64) / fs
    chirp = signal.chirp(t, f0=100.0, f1=6000.0, t1=1.0, method="logarithmic")
    envelope_shape = 0.6 * (0.3 + 0.7 * np.sin(np.pi * t) ** 2)
    x_np = (chirp * envelope_shape).astype(np.float32)

    x_tensor = torch.from_numpy(x_np)
    drive_val = 0.65
    drive_tensor = torch.full_like(x_tensor, drive_val)
    env_fast, env_slow = compute_envelopes(x_tensor, fs=fs)

    # Shape: [Batch=1, Time=48000, Features=4]
    u = torch.stack([x_tensor, drive_tensor, env_fast, env_slow], dim=-1).unsqueeze(0)

    with torch.no_grad():
        y_pred, _ = model(u, None)

    y_np = y_pred.squeeze(0).squeeze(-1).cpu().numpy().astype(np.float32)

    sf.write(out_dir / "input_chirp.wav", x_np, fs, subtype="FLOAT")
    sf.write(out_dir / "expected_output.wav", y_np, fs, subtype="FLOAT")
    print(f"Saved golden parity WAVs to {out_dir}/ (drive={drive_val})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate cabinet IR and PyTorch golden parity WAVs.")
    parser.add_argument("--force-ir", action="store_true", help="Overwrite existing cabinet IR WAV.")
    args = parser.parse_args()

    generate_default_cabinet_ir(Path("assets/irs/cab_4x12_48k.wav"), force=args.force_ir)
    generate_golden_parity_wavs(
        weights_path=Path("assets/weights/tube_gru_h16.json"),
        out_dir=Path("tests/golden"),
    )