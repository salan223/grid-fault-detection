import os
import numpy as np
import matplotlib.pyplot as plt
import pywt

RNG = np.random.default_rng(7)

class SimConfig:
    fs = 4800
    f0 = 60.0
    window_s = 0.20
    snr_db = 25.0

def add_awgn(x: np.ndarray, snr_db: float) -> np.ndarray:
    p_signal = np.mean(x**2)
    snr_lin = 10 ** (snr_db / 10)
    p_noise = p_signal / snr_lin
    noise = RNG.normal(0, np.sqrt(p_noise), size=x.shape)
    return x + noise

def three_phase_base(cfg: SimConfig, amp=1.0):
    n = int(cfg.fs * cfg.window_s)
    t = np.arange(n) / cfg.fs
    w = 2 * np.pi * cfg.f0
    va = amp * np.sin(w * t + 0)
    vb = amp * np.sin(w * t - 2*np.pi/3)
    vc = amp * np.sin(w * t + 2*np.pi/3)
    return t, np.vstack([va, vb, vc])

def inject_fault_return_k0(vabc: np.ndarray, cfg: SimConfig, fault_type: str):
    v = vabc.copy()
    n = v.shape[1]
    k0 = RNG.integers(int(0.30*n), int(0.60*n))
    sag = RNG.uniform(0.2, 0.6)
    burst_len = RNG.integers(int(0.02*n), int(0.08*n))

    def transient_burst(length):
        tt = np.arange(length) / cfg.fs
        return 0.35 * np.sin(2*np.pi*900*tt) * np.hanning(length)

    if fault_type == "NORMAL":
        return v, None

    if fault_type == "SLG_A":
        v[0, k0:] *= sag
        decay = np.exp(-np.arange(n-k0)/(0.02*cfg.fs))
        v[0, k0:] += 0.4 * decay
        bl = min(burst_len, n-k0)
        v[0, k0:k0+bl] += transient_burst(bl)
    elif fault_type == "LL_AB":
        v[0, k0:] *= sag
        v[1, k0:] *= sag
        v[0, k0:] += 0.15
        v[1, k0:] -= 0.15
        bl = min(burst_len, n-k0)
        v[0, k0:k0+bl] += transient_burst(bl)
        v[1, k0:k0+bl] += transient_burst(bl)
    elif fault_type == "LLG_AB":
        v[0, k0:] *= sag
        v[1, k0:] *= sag
        bl = min(burst_len, n-k0)
        v[0, k0:k0+bl] += transient_burst(bl)
        v[1, k0:k0+bl] += transient_burst(bl)
    elif fault_type == "ABC":
        v[:, k0:] *= sag
        bl = min(burst_len, n-k0)
        for p in range(3):
            v[p, k0:k0+bl] += transient_burst(bl)
    else:
        raise ValueError("Unknown fault type")

    return v, k0

def wavelet_detail_energies(sig: np.ndarray, wavelet="db4", level=4):
    coeffs = pywt.wavedec(sig, wavelet, level=level)
    energies = []
    for d in coeffs[1:]:
        energies.append(float(np.mean(d**2)))
    return np.array(energies)

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def main():
    cfg = SimConfig()
    ensure_dir("plots")

    classes = ["NORMAL", "SLG_A", "LL_AB", "LLG_AB", "ABC"]
    energies = {}

    for c in classes:
        amp = RNG.uniform(0.8, 1.2)
        t, vabc = three_phase_base(cfg, amp=amp)
        vabc, k0 = inject_fault_return_k0(vabc, cfg, c)

        # Add noise (keep same SNR for fairness)
        vabc[0] = add_awgn(vabc[0], cfg.snr_db)

        # Focus energy on a short window: 25 ms starting at fault (or mid-window if NORMAL)
        win_s = 0.025
        win_n = int(win_s * cfg.fs)

        if k0 is None:
            k0_use = int(0.50 * len(t))  # mid-window for NORMAL
        else:
            k0_use = k0

        start = max(0, min(k0_use, len(t) - win_n))
        seg = vabc[0, start:start+win_n]

        energies[c] = wavelet_detail_energies(seg, wavelet="db4", level=4)

    # Plot bars
    level = len(next(iter(energies.values())))
    x = np.arange(level)
    fig = plt.figure()
    width = 0.15
    for idx, c in enumerate(classes):
        plt.bar(x + idx*width, energies[c], width=width, label=c)

    plt.xticks(x + width*(len(classes)-1)/2, [f"D{l}" for l in range(1, level+1)])
    plt.xlabel("Wavelet Detail Level")
    plt.ylabel("Mean-square detail energy (fault-window)")
    plt.title("Fault-Window Wavelet Energy Signature (Phase A)")
    plt.legend()
    plt.tight_layout()
    out = os.path.join("plots", "wavelet_energy_fault_window_phaseA.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)

    print("Saved:", out)

if __name__ == "__main__":
    main()
