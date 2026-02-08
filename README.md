# GridFaultAI (grid-fault-detection)

AI-driven fault detection for smart distribution using 3-phase waveform windows and wavelet-based transient features.

## What it does
Given a short waveform window (0.2 s @ 4.8 kHz), the model outputs:
- Fault type: NORMAL, SLG_A, LL_AB, LLG_AB, ABC
- Confidence score (probability)
- Safety gate: low confidence → REVIEW instead of auto-labeling

## Results (demo)
Train/Test: 1875 / 625 samples (balanced classes)

- Overall accuracy: 98.08%
- Macro F1: 0.981
- Hardest class: LL_AB recall = 92.8%

### Safety gating (confidence threshold = 0.75)
On the 625 test events:
- Auto-classified: 84.64% (529/625)
- Sent to REVIEW: 15.36% (96/625)
- Accuracy on auto-classified cases: 100% (test set)

## Repo structure
- src/ : training + inference scripts
- plots/ : waveform and wavelet-energy figures
- results_pack/ : confusion matrix + classification report + metrics JSON
- inference_pack/ : threshold stats + confidence histogram + sample outputs

## How to run
Activate venv:
```bash
source .venv/bin/activate


Confirm it exists:
```bash
ls -la README.md

