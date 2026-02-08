import numpy as np
from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

# If you don't have pywt: pip install PyWavelets
import pywt

RNG = np.random.default_rng(7)


@dataclass
class SimConfig:
    fs: int = 4800  # samples/sec (80 samples/cycle @ 60 Hz)
    f0: float = 60.0
    window_s: float = 0.20  # 0.2 sec window (12 cycles)
    snr_db: float = 25.0


def add_awgn(x: np.ndarray, snr_db: float) -> np.ndarray:
    # Adds white noise to achieve approx SNR in dB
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
    vb = amp * np.sin(w * t - 2 * np.pi / 3)
    vc = amp * np.sin(w * t + 2 * np.pi / 3)
    return t, np.vstack([va, vb, vc])  # shape (3, n)


def inject_fault(vabc: np.ndarray, cfg: SimConfig, fault_type: str):
    """
    Simple fault injection:
    - SLG_A: phase A sag + DC offset burst
    - LL_AB: phases A,B sag oppositely
    - LLG_AB: A,B sag + transient burst
    - ABC: all three sag
    """
    v = vabc.copy()
    n = v.shape[1]
    # fault start between 30% and 60% into the window
    k0 = RNG.integers(int(0.30 * n), int(0.60 * n))
    sag = RNG.uniform(0.2, 0.6)  # remaining amplitude fraction after fault
    burst_len = RNG.integers(int(0.02 * n), int(0.08 * n))

    def transient_burst(length):
        # high-frequency burst
        tt = np.arange(length) / cfg.fs
        return 0.3 * np.sin(2 * np.pi * 900 * tt) * np.hanning(length)

    if fault_type == "NORMAL":
        return v

    if fault_type == "SLG_A":
        v[0, k0:] *= sag
        # add DC offset-ish decay
        decay = np.exp(-np.arange(n - k0) / (0.02 * cfg.fs))
        v[0, k0:] += 0.4 * decay
    elif fault_type == "LL_AB":
        v[0, k0:] *= sag
        v[1, k0:] *= sag
        v[0, k0:] += 0.15
        v[1, k0:] -= 0.15
    elif fault_type == "LLG_AB":
        v[0, k0:] *= sag
        v[1, k0:] *= sag
        bl = min(burst_len, n - k0)
        v[0, k0 : k0 + bl] += transient_burst(bl)
        v[1, k0 : k0 + bl] += transient_burst(bl)
    elif fault_type == "ABC":
        v[:, k0:] *= sag
    else:
        raise ValueError("Unknown fault type")

    return v


def wavelet_features(sig: np.ndarray, wavelet="db4", level=4):
    """
    sig: shape (n,)
    Return compact energy features from detail coefficients.
    """
    coeffs = pywt.wavedec(sig, wavelet, level=level)
    # coeffs[0] is approximation; coeffs[1:] are details
    feats = []
    for d in coeffs[1:]:
        feats.append(np.mean(np.abs(d)))
        feats.append(np.sqrt(np.mean(d**2)))  # RMS energy
        feats.append(np.max(np.abs(d)))
    return np.array(feats, dtype=float)


def extract_features(vabc: np.ndarray):
    # vabc shape (3, n)
    feats = []
    for ph in range(3):
        feats.append(wavelet_features(vabc[ph]))
    return np.concatenate(feats)


def make_dataset(cfg: SimConfig, n_per_class=600):
    classes = ["NORMAL", "SLG_A", "LL_AB", "LLG_AB", "ABC"]
    X, y = [], []
    for c in classes:
        for _ in range(n_per_class):
            amp = RNG.uniform(0.8, 1.2)
            _, vabc = three_phase_base(cfg, amp=amp)
            vabc = inject_fault(vabc, cfg, c)
            # add noise per phase
            for p in range(3):
                vabc[p] = add_awgn(vabc[p], cfg.snr_db)
            X.append(extract_features(vabc))
            y.append(c)
    return np.vstack(X), np.array(y)


def main():
    cfg = SimConfig()
    X, y = make_dataset(cfg, n_per_class=500)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=7, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=7,
        max_depth=None,
        class_weight="balanced_subsample",
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    print("Confusion matrix (rows=true, cols=pred):")
    labels = ["NORMAL", "SLG_A", "LL_AB", "LLG_AB", "ABC"]
    print(confusion_matrix(y_test, y_pred, labels=labels))
    print("\nReport:")
    print(classification_report(y_test, y_pred, digits=3))


if __name__ == "__main__":
    main()
