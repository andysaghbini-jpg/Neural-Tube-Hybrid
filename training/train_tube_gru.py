import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# deterministic dual-timescale envelope follower
def compute_envelopes(x: torch.Tensor, fs: int = 48000) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes fast and slow 1-pole envelopes.
    x: 1D tensor of shape [num_samples]
    """
    def one_pole_env(sig: torch.Tensor, attack_ms: float, release_ms: float) -> torch.Tensor:
        alpha_att = math.exp(-1.0 / (fs * (attack_ms * 0.001)))
        alpha_rel = math.exp(-1.0 / (fs * (release_ms * 0.001)))
        rect = torch.abs(sig).cpu().numpy()
        env = [0.0] * len(rect)
        state = 0.0
        for n, val in enumerate(rect):
            coeff = alpha_att if val > state else alpha_rel
            state = coeff * state + (1.0 - coeff) * val
            env[n] = state
        return torch.tensor(env, dtype=sig.dtype, device=sig.device)

    env_fast = one_pole_env(x, attack_ms=2.0, release_ms=15.0)
    env_slow = one_pole_env(x, attack_ms=25.0, release_ms=180.0)
    return env_fast, env_slow

# Conditioned residual GRU architecture H = 16, Input = 4
class ConditionedTubeGRU(nn.Module):
    """
    Real-Time Neural Audio Engine Core:
    Input u[n] = [x[n], drive_knob, env_fast[n], env_slow[n]] (4 features)
    Hidden State h[n] = 16 units
    Output y_hat[n] = x[n] + Linear(h[n]) (Residual Skip Connection)
    """
    def __init__(self, input_size: int = 4, hidden_size: int = 16):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

        # Initialize output head near zero so untrained network starts as clean bypass
        nn.init.uniform_(self.head.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.head.bias)

    def forward(self, u: torch.Tensor, h0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # u shape: [Batch, Time, 4] where u[:, :, 0:1] is dry audio x[n]
        x_dry = u[:, :, 0:1]
        gru_out, h_n = self.gru(u, h0)
        residual = self.head(gru_out)
        return x_dry + residual, h_n

    def export_weights_json(self, filepath: str) -> None:
        """Exports raw PyTorch state_dict keys for RTNeural::torch_helpers."""
        from pathlib import Path
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v.detach().cpu().tolist() for k, v in self.state_dict().items()}
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


#Composite perceptual audio loss : pre-emphasized ESR + DC + MRSTFT
class CompositeAudioLoss(nn.Module):
    def __init__(self, pre_emph_coeff: float = 0.85, fft_sizes: tuple[int, ...] = (512, 1024, 2048)):
        super().__init__()
        self.alpha = pre_emph_coeff
        self.fft_sizes = fft_sizes
        for n_fft in fft_sizes:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft))

    def pre_emphasis(self, sig: torch.Tensor) -> torch.Tensor:
        # H(z) = 1 - alpha * z^-1
        prev = F.pad(sig[:, :-1], (1, 0))
        return sig - self.alpha * prev

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        # Squeeze trailing channel dim -> [Batch, Time]
        yp = y_pred.squeeze(-1)
        yt = y_true.squeeze(-1)
        eps = 1e-7

        # Pre-emphasized Error-to-Signal Ratio
        yp_pre = self.pre_emphasis(yp)
        yt_pre = self.pre_emphasis(yt)
        esr_loss = torch.sum((yt_pre - yp_pre) ** 2) / (torch.sum(yt_pre ** 2) + 1e-5)
        esr_loss = torch.mean(esr_loss)

        # DC Offset Loss
        dc_err = (torch.mean(yt, dim=-1) - torch.mean(yp, dim=-1)) ** 2
        dc_norm = torch.mean(yt ** 2, dim=-1) + eps
        dc_loss = torch.mean(dc_err / dc_norm)

        # Multi-Resolution STFT Loss (Spectral Convergence + Log-Magnitude L1)
        mrstft_loss = torch.tensor(0.0, device=yp.device)
        for n_fft in self.fft_sizes:
            hop = n_fft // 4
            win = getattr(self, f"win_{n_fft}")
            Sp = torch.abs(torch.stft(yp, n_fft=n_fft, hop_length=hop, window=win, return_complex=True))
            St = torch.abs(torch.stft(yt, n_fft=n_fft, hop_length=hop, window=win, return_complex=True))

            sc_loss = torch.norm(St - Sp, p="fro") / (torch.norm(St, p="fro") + eps)
            mag_loss = F.l1_loss(torch.log(St + eps), torch.log(Sp + eps))
            mrstft_loss = mrstft_loss + (sc_loss + mag_loss)

        mrstft_loss = mrstft_loss / len(self.fft_sizes)
        total_loss = esr_loss + 0.1 * dc_loss + 0.5 * mrstft_loss

        metrics = {
            "total": float(total_loss.item()),
            "esr_db": float(10.0 * math.log10(max(esr_loss.item(), 1e-12))),
            "mrstft": float(mrstft_loss.item()),
        }
        return total_loss, metrics

# Synthetic Hardware Reference Generator & Burn in BPTT training loop
class TubeAmpDataset(Dataset):
    def __init__(self, u_full: torch.Tensor, y_full: torch.Tensor, burn_len: int = 512, train_len: int = 2048):
        self.u = u_full
        self.y = y_full
        self.chunk_len = burn_len + train_len
        self.stride = train_len
        self.num_chunks = (len(u_full) - self.chunk_len) // self.stride

    def __len__(self) -> int:
        return self.num_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        end = start + self.chunk_len
        return self.u[start:end], self.y[start:end]

def generate_synthetic_hardware_capture(num_samples: int = 48000 * 6, fs: int = 48000):
    """Generates a multi-frequency dynamic test signal & simulates an analog tube stage with sag."""
    t = torch.arange(num_samples, dtype=torch.float32) / fs
    # Dynamic amplitude modulation + multi-tone musical excitation
    amp_env = 0.5 * (1.0 + torch.sin(2.0 * math.pi * 1.5 * t)) * torch.exp(-0.2 * (t % 1.0))
    x = amp_env * (
        0.6 * torch.sin(2.0 * math.pi * 110.0 * t) +
        0.3 * torch.sin(2.0 * math.pi * 440.0 * t) +
        0.1 * torch.sin(2.0 * math.pi * 1760.0 * t)
    )
    drive_knob = torch.linspace(0.2, 1.0, num_samples)
    env_fast, env_slow = compute_envelopes(x, fs)

    # Simulate true dynamic tube behavior: drive drops under heavy power-supply sag (env_slow),
    # while bias shifts dynamically with fast transient charge (env_fast)
    effective_drive = (1.0 + 6.0 * drive_knob) / (1.0 + 0.8 * env_slow)
    dynamic_bias = 0.18 + 0.15 * env_fast - 0.10 * env_slow
    y_target = torch.tanh(effective_drive * x + dynamic_bias) - torch.tanh(dynamic_bias)

    u_features = torch.stack([x, drive_knob, env_fast, env_slow], dim=-1)
    return u_features, y_target.unsqueeze(-1)

if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    burn_len, train_len = 512, 2048
    u_data, y_data = generate_synthetic_hardware_capture(num_samples=48000 * 8)
    dataset = TubeAmpDataset(u_data, y_data, burn_len=burn_len, train_len=train_len)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = ConditionedTubeGRU(input_size=4, hidden_size=16).to(device)
    criterion = CompositeAudioLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-5)

    epochs = 50
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    best_esr_db = float("inf")
    for epoch in range(1, epochs + 1):
        total_sum, esr_sum, mrstft_sum, steps = 0.0, 0.0, 0.0, 0
        for u_batch, y_batch in loader:
            u_batch, y_batch = u_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()

            with torch.no_grad():
                _, h_warm = model(u_batch[:, :burn_len, :], None)

            y_pred, _ = model(u_batch[:, burn_len:, :], h_warm.detach())
            loss, m = criterion(y_pred, y_batch[:, burn_len:, :])

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_sum += m["total"]
            esr_sum += 10.0 ** (m["esr_db"] / 10.0)
            mrstft_sum += m["mrstft"]
            steps += 1

        scheduler.step()
        avg_esr_db = 10.0 * math.log10(max(esr_sum / steps, 1e-12))

        if avg_esr_db < best_esr_db:
            best_esr_db = avg_esr_db
            model.export_weights_json("assets/weights/tube_gru_h16.json")

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d} | Avg Loss: {total_sum/steps:.4f} "
                f"| Avg Pre-Emph ESR: {avg_esr_db:6.2f} dB (Best: {best_esr_db:6.2f} dB) "
                f"| Avg MRSTFT: {mrstft_sum/steps:.4f}")

    model.export_weights_json("assets/weights/tube_gru_h16.json")
    print("Exported trained weights to assets/weights/tube_gru_h16.json")