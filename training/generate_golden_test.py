import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
import torch

from train_tube_gru import ConditionedTubeGRU, compute_envelopes

FS = 48000


def generate_default_cabinet_ir(out_path: Path, fs: int = FS, num_samples: int = 1920) -> None:
    """Synthesizes a 40 ms (1920-sample) 4x12 guitar cabinet impulse response at 48 kHz."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"Keeping existing cabinet IR at {out_path}")
        return

    impulse = np.zeros(num_samples, dtype=np.float64)
    impulse[0] = 1.0

    # Speaker cone roll-off (steep low-pass ~5.2 kHz) + cabinet low-end roll-off (~85 Hz)
    b_lp, a_lp = signal.butter(4, 5200.0 / (fs * 0.5), btype="low")
    b_hp, a_hp = signal.butter(2, 85.0 / (fs * 0.5), btype="high")
    ir = signal.lfilter(b_hp, a_hp, signal.lfilter(b_lp, a_lp, impulse))

    # Add subtle cabinet box thump (115 Hz) and cone presence (2.1 kHz)
    t = np.arange(num_samples) / fs
    box_resonance = 0.12 * np.exp(-t / 0.008) * np.sin(2.0 * np.pi * 115.0 * t)
    cone_presence = 0.05 * np.exp(-t / 0.003) * np.sin(2.0 * np.pi * 2100.0 * t)
    ir = ir + box_resonance + cone_presence

    # Smooth tail fade-out so the IR terminates cleanly at zero
    fade_len = 128
    ir[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    # Normalize to unity maximum spectral gain (prevents unexpected clipping in DAW)
    max_mag = np.max(np.abs(np.fft.rfft(ir)))
    ir = (ir / max(max_mag, 1e-9)).astype(np.float32)

    sf.write(out_path, ir, fs, subtype="FLOAT")
    print(f"Generated default 4x12 cabinet IR at {out_path} ({num_samples} samples)")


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
    generate_default_cabinet_ir(Path("assets/irs/cab_4x12_48k.wav"))
    generate_golden_parity_wavs(
        weights_path=Path("assets/weights/tube_gru_h16.json"),
        out_dir=Path("tests/golden"),
    )