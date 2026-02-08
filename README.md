# GridFaultAI (grid-fault-detection)

AI-driven fault detection for smart distribution using 3-phase waveform windows and wavelet-based transient features, with a **safety-first confidence gate** for operational use.

This project is designed as a **Smart Grid / utility analytics** portfolio demo aligned with reliability and grid-modernization workflows (fault triage, disturbance review, and reducing incorrect automated actions).

---

## What it does

Given a short 3-phase waveform window (default **0.2 s @ 4.8 kHz**), the pipeline outputs:

- **Fault type classification**: `NORMAL`, `SLG_A`, `LL_AB`, `LLG_AB`, `ABC`
- **Confidence score** (max predicted probability)
- **Decision gate**: if confidence is below a threshold → **`REVIEW`** (route to engineer/operator review)

This “confidence gating” is meant to reflect a **utility-safe** approach: only auto-act on high confidence, and route ambiguous events to review.

---

## Results (current demo)

**Dataset:** synthetic 3-phase 60 Hz waveforms with injected faults + noise (balanced classes)  
**Train/Test split:** 1875 / 625 samples

### Classification performance
- **Accuracy:** **98.08%**  
- **Macro F1:** **0.981**  
- Most challenging class: **`LL_AB` recall = 92.8%** (some similarity to `LLG_AB` transient signatures)

### Safety gating (confidence threshold = 0.75)
On the **625** test events:
- **Auto-classified:** **84.64%** (529/625)
- **Routed to REVIEW:** **15.36%** (96/625)
- **Accuracy on auto-classified cases:** **100%** (test set)

---

## Repo structure

- `app.py`  
  Streamlit demo UI (generate sample → run inference → visualize diagnostics + artifacts)

- `src/`  
  Core scripts and logic
  - `core.py` — waveform generation, fault injection, wavelet features
  - `fault_detection_mvp.py` — baseline training/evaluation
  - `fault_inference_demo.py` — confidence gating demo (terminal)
  - `fault_inference_demo_export.py` — exports inference artifacts
  - `export_results_pack.py` — exports evaluation artifacts
  - `plot_examples.py` — waveform example plots
  - `plot_energy_fault_window.py` — fault-window wavelet energy plots
  - `data_comtrade_stub.py` — placeholder for real utility data ingestion (future work)

- `plots/`  
  Waveform and feature plots (slide-ready visuals)

- `results_pack/`  
  Saved evaluation artifacts:
  - `confusion_matrix.png`
  - `classification_report.txt`
  - `results_summary.json`

- `inference_pack/`  
  Saved “ops-style” artifacts:
  - `confidence_hist.png`
  - `threshold_stats.json`
  - `inference_samples.csv`

---

## Setup

### 1) Create & activate a virtual environment
```bash
cd grid-fault-detection
python3 -m venv .venv
source .venv/bin/activate

python3 -m pip install -U pip
python3 -m pip install numpy scikit-learn PyWavelets matplotlib streamlit joblib pandas

python3 -m streamlit run app.py
