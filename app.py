import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import os
import pywt
import json
import pandas as pd
from pathlib import Path

from src.core import SimConfig, CLASSES, make_dataset, generate_one, extract_features

MODEL_PATH = "model.joblib"

st.set_page_config(page_title="GridFaultAI", layout="wide")
st.title("GridFaultAI — Smart Distribution Fault Detection (Demo)")

cfg = SimConfig()


@st.cache_resource
def load_or_train():
    if os.path.exists(MODEL_PATH):
        clf = joblib.load(MODEL_PATH)
        return clf, "Loaded saved model.joblib"
    # Train quickly if no saved model yet
    X, y = make_dataset(cfg, n_per_class=500)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=7, stratify=y
    )
    clf = RandomForestClassifier(
        n_estimators=300, random_state=7, class_weight="balanced_subsample"
    )
    clf.fit(Xtr, ytr)
    joblib.dump(clf, MODEL_PATH)
    return clf, "Trained new model and saved model.joblib"


clf, status_msg = load_or_train()
st.caption(status_msg)

left, right = st.columns([1, 1])

with left:
    st.subheader("1) Choose / Generate an event")
    fault_type = st.selectbox("Fault type to generate", CLASSES, index=0)
    snr_db = st.slider(
        "Noise level (SNR dB)", min_value=10, max_value=40, value=25, step=1
    )
    threshold = st.slider("Confidence gate (below → REVIEW)", 0.50, 0.99, 0.75, 0.01)

    if st.button("Generate sample"):
        cfg.snr_db = float(snr_db)
        t, vabc, k0 = generate_one(cfg, fault_type)
        st.session_state["t"] = t
        st.session_state["vabc"] = vabc
        st.session_state["k0"] = k0

with right:
    st.subheader("2) Run inference")
    if "vabc" not in st.session_state:
        st.info("Click **Generate sample** first.")
    else:
        vabc = st.session_state["vabc"]
        x = extract_features(vabc).reshape(1, -1)

        probs = clf.predict_proba(x)[0]
        pred_idx = int(np.argmax(probs))
        pred = clf.classes_[pred_idx]
        conf = float(np.max(probs))
        final = pred if conf >= threshold else "REVIEW"

        st.metric("Predicted", pred)
        st.metric("Confidence", f"{conf:.3f}")
        st.metric("Final Decision", final)

        if final == "REVIEW":
            st.warning("Low confidence → route to operator review (safety-first).")
        else:
            st.success("High confidence → safe to auto-classify (demo assumption).")

st.divider()
st.subheader("Diagnostics")

if "vabc" in st.session_state:
    t = st.session_state["t"]
    vabc = st.session_state["vabc"]
    k0 = st.session_state["k0"]

    # Recompute inference so we can plot probabilities
    x = extract_features(vabc).reshape(1, -1)
    probs = clf.predict_proba(x)[0]
    pred_idx = int(np.argmax(probs))
    pred = clf.classes_[pred_idx]
    conf = float(np.max(probs))

    col1, col2 = st.columns(2)

    # --- Graph 1: 3-phase waveform ---
    with col1:
        st.markdown("**Waveform (3-phase)**")
        fig1 = plt.figure()
        plt.plot(t, vabc[0], label="Phase A", linewidth=1.2)
        plt.plot(t, vabc[1], label="Phase B", linewidth=1.2)
        plt.plot(t, vabc[2], label="Phase C", linewidth=1.2)
        if k0 is not None:
            plt.axvline(t[k0], linestyle="--", linewidth=1.5, label="Fault start")
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude (p.u.)")
        plt.title("Generated Event Waveform")
        plt.legend()
        plt.tight_layout()
        st.pyplot(fig1)

    # --- Graph 2: Phase A zoom ---
    with col2:
        st.markdown("**Phase A (zoomed)**")
        fig2 = plt.figure()
        plt.plot(t, vabc[0], linewidth=1.2)
        if k0 is not None:
            plt.axvline(t[k0], linestyle="--", linewidth=1.5)
            # zoom around fault start ± 40 ms
            t0 = t[k0]
            plt.xlim(max(t[0], t0 - 0.04), min(t[-1], t0 + 0.06))
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude (p.u.)")
        plt.title("Phase A Zoom")
        plt.tight_layout()
        st.pyplot(fig2)

    # Utility: wavelet detail energies
    def wavelet_detail_energies(sig, wavelet="db4", level=4):
        coeffs = pywt.wavedec(sig, wavelet, level=level)
        # coeffs[1:] are details D1..Dlevel
        return [float(np.mean(d**2)) for d in coeffs[1:]]

    col3, col4 = st.columns(2)

    # --- Graph 3: Wavelet detail energy bars (Phase A) ---
    with col3:
        st.markdown("**Wavelet detail energy (Phase A)**")
        # Use a short window near fault if available (better visuals)
        fs = cfg.fs
        win_n = int(0.025 * fs)  # 25 ms
        if k0 is None:
            start = int(0.50 * len(t))
        else:
            start = int(min(k0, len(t) - win_n))
        start = max(0, min(start, len(t) - win_n))
        seg = vabc[0, start : start + win_n]

        energies = wavelet_detail_energies(seg, wavelet="db4", level=4)
        fig3 = plt.figure()
        xs = np.arange(1, len(energies) + 1)
        plt.bar(xs, energies)
        plt.xticks(xs, [f"D{i}" for i in xs])
        plt.xlabel("Detail level")
        plt.ylabel("Mean-square energy")
        plt.title("Fault-window wavelet energy")
        plt.tight_layout()
        st.pyplot(fig3)

    # --- Graph 4: Probability breakdown across classes ---
    with col4:
        st.markdown("**Model probability by class**")
        # Align probs with displayed CLASSES order if possible
        class_order = list(clf.classes_)
        fig4 = plt.figure()
        xs = np.arange(len(class_order))
        plt.bar(xs, probs)
        plt.xticks(xs, class_order, rotation=25, ha="right")
        plt.ylim(0, 1.0)
        plt.xlabel("Class")
        plt.ylabel("Probability")
        plt.title(f"Prediction: {pred} (conf={conf:.3f})")
        plt.tight_layout()
        st.pyplot(fig4)

else:
    st.info("Generate a sample first to see diagnostics.")

import json
import pandas as pd
from pathlib import Path

st.divider()
st.subheader("Artifacts: results_pack / inference_pack / plots")
st.caption(
    "This section shows the saved outputs produced by the training, evaluation, and inference scripts. "
    "It’s meant to mimic what an engineer/operator would review after running the pipeline."
)


def list_images(folder: str):
    p = Path(folder)
    if not p.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted([str(x) for x in p.iterdir() if x.suffix.lower() in exts])


def read_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


tabs = st.tabs(["Summary", "Results Pack", "Inference Pack", "Plots"])

# ---------- Summary ----------
with tabs[0]:
    st.markdown("### Summary")
    st.write(
        "Quick snapshot of model performance and safety gating. "
        "Use this tab for your slide-level numbers."
    )

    summary_path = Path("results_pack") / "results_summary.json"
    thresh_path = Path("inference_pack") / "threshold_stats.json"

    colA, colB = st.columns(2)

    if summary_path.exists():
        summary = read_json(str(summary_path))
        colA.metric("Accuracy", f"{summary['accuracy']*100:.2f}%")
        colA.metric("Macro F1", f"{summary['macro_avg_f1']:.3f}")
        colA.write(
            "**Per-class recall** (how many of each true fault type are caught):"
        )
        colA.json(summary["per_class_recall"])
    else:
        colA.info("results_pack/results_summary.json not found")

    if thresh_path.exists():
        th = read_json(str(thresh_path))
        # pull the key gating thresholds if present
        colB.write(
            "**Confidence gating** (how many cases are auto-classified vs REVIEW):"
        )
        colB.json(th)
        colB.caption(
            "Interpretation: higher thresholds reduce automation but increase safety. "
            "A good demo value is 0.75 (balance of coverage + conservative behavior)."
        )
    else:
        colB.info("inference_pack/threshold_stats.json not found")

# ---------- Results Pack ----------
with tabs[1]:
    st.markdown("### Results Pack")
    st.write(
        "Evaluation artifacts generated from the held-out test set. "
        "This is the standard ML performance report."
    )

    cm_path = Path("results_pack") / "confusion_matrix.png"
    rep_path = Path("results_pack") / "classification_report.txt"
    summ_path = Path("results_pack") / "results_summary.json"

    if cm_path.exists():
        st.image(str(cm_path), caption="Confusion Matrix", width=780)
        st.caption(
            "How to read: rows are the **true** class, columns are the **predicted** class. "
            "Values on the diagonal are correct predictions. Off-diagonal values are confusions "
            "(e.g., LL_AB sometimes looks like LLG_AB in transient signatures)."
        )
    else:
        st.info("confusion_matrix.png not found")

    if rep_path.exists():
        st.markdown("**classification_report.txt**")
        st.code(rep_path.read_text(), language="text")
        st.caption(
            "Precision = when we predict a class, how often we're right. "
            "Recall = out of all real events of a class, how many we catch. "
            "F1 = balance of precision and recall."
        )
    else:
        st.info("classification_report.txt not found")

    if summ_path.exists():
        st.markdown("**results_summary.json**")
        st.json(read_json(str(summ_path)))
        st.caption(
            "Machine-readable version of the key metrics used for slides and reporting."
        )
    else:
        st.info("results_summary.json not found")

# ---------- Inference Pack ----------
with tabs[2]:
    st.markdown("### Inference Pack")
    st.write(
        "Operational-style artifacts: confidence distribution, sample decisions, and threshold trade-offs. "
        "This is what supports the safety-first story."
    )

    hist_path = Path("inference_pack") / "confidence_hist.png"
    csv_path = Path("inference_pack") / "inference_samples.csv"
    th_path = Path("inference_pack") / "threshold_stats.json"

    if hist_path.exists():
        st.image(str(hist_path), caption="Confidence Histogram", width=780)
        st.caption(
            "Shows how confident the model is across the test set. "
            "More mass near 1.0 = more high-confidence decisions. "
            "This supports choosing a confidence gate (e.g., 0.75)."
        )

    if csv_path.exists():
        st.markdown("**inference_samples.csv**")
        df = pd.read_csv(str(csv_path))
        st.dataframe(df, use_container_width=False, width=780)
        st.caption(
            "A small set of sample events showing: true label, predicted label, confidence, "
            "and the final decision after applying the confidence gate (ACCEPT vs REVIEW)."
        )
    else:
        st.info("inference_samples.csv not found")

    if th_path.exists():
        st.markdown("**threshold_stats.json**")
        st.json(read_json(str(th_path)))
        st.caption(
            "Trade-off table: as threshold increases, automation decreases (more REVIEW), "
            "but accepted-only accuracy typically rises (safer auto decisions)."
        )
    else:
        st.info("threshold_stats.json not found")

# ---------- Plots ----------
with tabs[3]:
    st.markdown("### Plots")
    st.write(
        "Waveform examples and feature visualizations used to explain the physics + ML link. "
        "These are great for Slide 3 (Technical Detail)."
    )

    imgs = list_images("plots")
    if not imgs:
        st.info("No images found in plots/")
    else:
        # 2 columns, smaller images
        cols = st.columns(2)
        for i, img in enumerate(imgs):
            name = Path(img).name

            # caption text based on file name
            if name.startswith("waveform_"):
                expl = (
                    "3-phase voltage waveform example. The dashed line (if present) marks fault start. "
                    "Faults create sags/transients that differ by type."
                )
            elif "wavelet_energy" in name:
                expl = (
                    "Wavelet detail energy signature. Higher energy at certain detail levels indicates transient content. "
                    "Different faults produce different energy fingerprints."
                )
            else:
                expl = "Saved figure produced by the pipeline."

            cols[i % 2].image(img, caption=name, width=520)
            cols[i % 2].caption(expl)
