"""
Future work: COMTRADE/PMU ingestion.

Utilities often store fault recordings as COMTRADE (CFG + DAT) or PMU streams.
This stub shows how the pipeline will accept real recordings without changing the ML core.
"""

from typing import Tuple
import numpy as np

def load_comtrade_folder(folder_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Args:
        folder_path: path containing COMTRADE files (.cfg/.dat) per event

    Returns:
        X: feature matrix (num_events, num_features)
        y: labels (num_events,)
    Notes:
        - In real deployment, labels come from protection logs / outage management systems.
        - This function should parse recordings, segment into windows, then reuse extract_features().
    """
    raise NotImplementedError("TODO: implement COMTRADE parsing and windowing")
