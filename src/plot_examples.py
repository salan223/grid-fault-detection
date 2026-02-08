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
        return 0.3 * np.sin(2*np.pi*900*tt) * np.hanning(length)

    if fault_type == "NORMAL":
        return v, None

    if fault_type == "SLG_A":
        v[0, k0:] *= sag
        decay = np.exp(-np.arange(n-k0)/(0.02*cfg.fs))
        v[0, k0:] += 0.4 * decay
    elif fault_type == "LL_AB":
        v[0, k0:] *= sag
        v[1, k0:] *= sag
        v[0, k0:] += 0.15
        v[1, k0:] -= 0.15
    elif fault_type == "LLG_AB":
        v[0, k0:] *= sag
        v[1, k0:] *= sag
        bl = min(burst_len, n-k0)
        v[0, k0:k0+bl] += transient_burst(bl)
        v[1, k0:k0+bl] += transient_burst(bl)
    elif fault_type == "ABC":
        v[:, k0:] *= sag
    else:
        raise ValueError("Unknown fault type")

    return v, k0

def wavelet_detail_energies(sig: np.ndarray, wavelet="db4", level=4):
    coeffs = pywt.wavedec(sig, wavelet, level=level)
    # details are coeffs[1:]
    energies = []
    for d in coeffs[1:]:
        energies.append(float(np.mean(d**2)))  # mean square energy
    return np.array(energies)

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def plot_waveforms(t, vabc, k0, title, outpath):
    fig = plt.figure()
    labels = ["Phase A", "Phase B", "Phase C"]
    for i in range(3):
        plt.plot(t, vabc[i], label=labels[i], linewidth=1.2)
    if k0 is not None:
        plt.axvline(t[k0], linestyle="--", linewidth=1.5)
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (p.u.)")
    plt.legend()
    plt.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

def plot_energy_bars(energies_by_class, outpath):
    # energies_by_class: dict[class_name] = energies array length=level
    classes = list(energies_by_class.keys())
    level = len(next(iter(energies_by_class.values())))
    x = np.arange(level)

    fig = plt.figure()
    width = 0.15 if len(classes) >= 4 else 0.2
    for idx, c in enumerate(classes):
        plt.bar(x + idx*width, energies_by_class[c], width=width, label=c)

    plt.xticks(x + width*(len(classes)-1)/2, [f"D{l}" for l in range(1, level+1)])
    plt.xlabel("Wavelet Detail Level (higher ~ lower frequency)")
    plt.ylabel("Mean-square detail energy")
    plt.title("Wavelet Detail Energy Signature (Phase A)")
    plt.legend()
    plt.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

def main():
    cfg = SimConfig()
    ensure_dir("plots")

    classes = ["NORMAL", "SLG_A", "LL_AB", "LLG_AB", "ABC"]

    # Generate and save waveform plots (one example each)
    for c in classes:
        amp = RNG.uniform(0.8, 1.2)
        t, vabc = three_phase_base(cfg, amp=amp)
        vabc, k0 = inject_fault_return_k0(vabc, cfg, c)

        # add noise
        for p in range(3):
            vabc[p] = add_awgn(vabc[p], cfg.snr_db)

        title = f"3-Phase Waveform Example: {c}"
        out = os.path.join("plots", f"waveform_{c}.png")
        plot_waveforms(t, vabc, k0, title, out)

    # Compare wavelet detail energies on Phase A across classes
    energies = {}
    for c in classes:
        amp = RNG.uniform(0.8, 1.2)
        t, vabc = three_phase_base(cfg, amp=amp)
        vabc, _ = inject_fault_return_k0(vabc, cfg, c)
        vabc[0] = add_awgn(vabc[0], cfg.snr_db)
        energies[c] = wavelet_detail_energies(vabc[0], wavelet="db4", level=4)

    plot_energy_bars(energies, os.path.join("plots", "wavelet_energy_phaseA.png"))

    print("Saved plots to ./plots")
    for c in classes:
        print(f" - plots/waveform_{c}.png")
    print(" - plots/wavelet_energy_phaseA.png")

if __name__ == "__main__":
    main()
