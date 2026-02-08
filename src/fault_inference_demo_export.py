import os, json, csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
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

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def compute_threshold_stats(y_true, y_pred, conf, thresholds):
    stats = {}
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    conf = np.array(conf)

    overall_acc = float(accuracy_score(y_true, y_pred))
    stats["overall_accuracy_no_gate"] = overall_acc

    for th in thresholds:
        accept = conf >= th
        n_total = int(len(conf))
        n_accept = int(np.sum(accept))
        n_review = n_total - n_accept

        if n_accept > 0:
            acc_accept = float(accuracy_score(y_true[accept], y_pred[accept]))
        else:
            acc_accept = None

        stats[str(th)] = {
            "threshold": float(th),
            "total": n_total,
            "accepted": n_accept,
            "review": n_review,
            "accepted_fraction": float(n_accept / n_total),
            "accuracy_on_accepted_only": acc_accept,
        }
    return stats

def main():
    cfg = SimConfig()
    outdir = "inference_pack"
    ensure_dir(outdir)

    # Train model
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

    # Full-test confidences
    probs_all = clf.predict_proba(X_test)
    pred_all = clf.classes_[np.argmax(probs_all, axis=1)]
    conf_all = np.max(probs_all, axis=1)

    # Save confidence histogram
    fig = plt.figure()
    plt.hist(conf_all, bins=30)
    plt.xlabel("Model confidence (max predicted probability)")
    plt.ylabel("Count")
    plt.title("Confidence Distribution on Test Set")
    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "confidence_hist.png"), dpi=220)
    plt.close(fig)

    # Threshold stats
    thresholds = [0.60, 0.75, 0.90]
    stats = compute_threshold_stats(y_test, pred_all, conf_all, thresholds)
    with open(os.path.join(outdir, "threshold_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    # Save a 12-row sample table (like your terminal demo)
    sample_n = 12
    idxs = RNG.choice(len(X_test), size=sample_n, replace=False)
    probs = clf.predict_proba(X_test[idxs])
    preds = clf.classes_[np.argmax(probs, axis=1)]
    confs = np.max(probs, axis=1)

    gate_th = 0.75
    rows = []
    for i in range(sample_n):
        true = str(y_test[idxs[i]])
        pred = str(preds[i])
        conf = float(confs[i])
        final = pred if conf >= gate_th else "REVIEW"
        rows.append({
            "true": true,
            "pred": pred,
            "confidence": round(conf, 4),
            "threshold": gate_th,
            "final": final
        })

    with open(os.path.join(outdir, "inference_samples.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["true","pred","confidence","threshold","final"])
        writer.writeheader()
        writer.writerows(rows)

    print("Saved inference pack to ./inference_pack")
    print(" - inference_pack/inference_samples.csv")
    print(" - inference_pack/threshold_stats.json")
    print(" - inference_pack/confidence_hist.png")

if __name__ == "__main__":
    main()
