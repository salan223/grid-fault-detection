import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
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

def inject_fault(vabc: np.ndarray, cfg: SimConfig, fault_type: str):
    v = vabc.copy()
    n = v.shape[1]
    k0 = RNG.integers(int(0.30*n), int(0.60*n))
    sag = RNG.uniform(0.2, 0.6)
    burst_len = RNG.integers(int(0.02*n), int(0.08*n))

    def transient_burst(length):
        tt = np.arange(length) / cfg.fs
        return 0.3 * np.sin(2*np.pi*900*tt) * np.hanning(length)

    if fault_type == "NORMAL":
        return v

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

    return v

def wavelet_features(sig: np.ndarray, wavelet="db4", level=4):
    coeffs = pywt.wavedec(sig, wavelet, level=level)
    feats = []
    for d in coeffs[1:]:
        feats.append(np.mean(np.abs(d)))
        feats.append(np.sqrt(np.mean(d**2)))
        feats.append(np.max(np.abs(d)))
    return np.array(feats, dtype=float)

def extract_features(vabc: np.ndarray):
    feats = []
    for ph in range(3):
        feats.append(wavelet_features(vabc[ph]))
    return np.concatenate(feats)

def make_dataset(cfg: SimConfig, n_per_class=500):
    classes = ["NORMAL", "SLG_A", "LL_AB", "LLG_AB", "ABC"]
    X, y = [], []
    for c in classes:
        for _ in range(n_per_class):
            amp = RNG.uniform(0.8, 1.2)
            _, vabc = three_phase_base(cfg, amp=amp)
            vabc = inject_fault(vabc, cfg, c)
            for p in range(3):
                vabc[p] = add_awgn(vabc[p], cfg.snr_db)
            X.append(extract_features(vabc))
            y.append(c)
    return np.vstack(X), np.array(y), classes

def main():
    cfg = SimConfig()
    X, y, classes = make_dataset(cfg, n_per_class=500)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=7, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=7,
        class_weight="balanced_subsample"
    )
    clf.fit(X_train, y_train)

    # Baseline report
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, digits=3))

    # Demo inference on 12 random samples with confidence gating
    threshold = 0.75
    idxs = RNG.choice(len(X_test), size=12, replace=False)

    print("\n--- Inference Demo (with confidence gating) ---")
    print(f"Threshold = {threshold:.2f} (below => REVIEW)\n")

    probs = clf.predict_proba(X_test[idxs])
    preds = clf.classes_[np.argmax(probs, axis=1)]
    confs = np.max(probs, axis=1)

    for i, idx in enumerate(idxs):
        true = y_test[idx]
        pred = preds[i]
        conf = confs[i]
        final = pred if conf >= threshold else "REVIEW"
        print(f"True={true:7s}  Pred={pred:7s}  Conf={conf:.3f}  Final={final}")

if __name__ == "__main__":
    main()
