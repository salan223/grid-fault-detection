import os, json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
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
    vb = amp * np.sin(w * t - 2 * np.pi / 3)
    vc = amp * np.sin(w * t + 2 * np.pi / 3)
    return t, np.vstack([va, vb, vc])


def inject_fault(vabc: np.ndarray, cfg: SimConfig, fault_type: str):
    v = vabc.copy()
    n = v.shape[1]
    k0 = RNG.integers(int(0.30 * n), int(0.60 * n))
    sag = RNG.uniform(0.2, 0.6)
    burst_len = RNG.integers(int(0.02 * n), int(0.08 * n))

    def transient_burst(length):
        tt = np.arange(length) / cfg.fs
        return 0.3 * np.sin(2 * np.pi * 900 * tt) * np.hanning(length)

    if fault_type == "NORMAL":
        return v

    if fault_type == "SLG_A":
        v[0, k0:] *= sag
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
    return np.vstack(X), np.array(y)


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def main():
    cfg = SimConfig()
    outdir = "results_pack"
    ensure_dir(outdir)

    X, y = make_dataset(cfg, n_per_class=500)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=7, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=300, random_state=7, class_weight="balanced_subsample"
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    labels = ["NORMAL", "SLG_A", "LL_AB", "LLG_AB", "ABC"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report = classification_report(y_test, y_pred, digits=3, output_dict=True)
    report_txt = classification_report(y_test, y_pred, digits=3)

    # Save report text
    with open(os.path.join(outdir, "classification_report.txt"), "w") as f:
        f.write(report_txt)

    # Save key numbers JSON
    summary = {
        "accuracy": float(report["accuracy"]),
        "macro_avg_f1": float(report["macro avg"]["f1-score"]),
        "weighted_avg_f1": float(report["weighted avg"]["f1-score"]),
        "per_class_recall": {k: float(report[k]["recall"]) for k in labels},
        "per_class_precision": {k: float(report[k]["precision"]) for k in labels},
        "test_samples": int(len(y_test)),
        "train_samples": int(len(y_train)),
        "classes": labels,
    }
    with open(os.path.join(outdir, "results_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Plot confusion matrix image
    fig = plt.figure()
    plt.imshow(cm)
    plt.xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
    plt.yticks(np.arange(len(labels)), labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    thresh = cm.max() * 0.5  # 50% of max count

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] < thresh else "black"
            plt.text(
                j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12
            )
    plt.tight_layout()
    fig.savefig(os.path.join(outdir, "confusion_matrix.png"), dpi=220)
    plt.close(fig)

    print("Saved results pack to ./results_pack")
    print(" - results_pack/confusion_matrix.png")
    print(" - results_pack/classification_report.txt")
    print(" - results_pack/results_summary.json")


if __name__ == "__main__":
    main()
