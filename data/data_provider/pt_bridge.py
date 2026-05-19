"""Build tsdm-style DataFrames from KAFNet ``.pt`` caches when parquet is absent."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.loaders.paths import pt_exists
from data.loaders.physionet import PhysioNet

PHYSIONET_TS_COLS = PhysioNet.params[5:]
USHCN_CHANNELS = ["SNOW", "SNWD", "PRCP", "TMAX", "TMIN"]


def physionet_pt_to_dataframe(root: str | Path) -> pd.DataFrame:
    pn = PhysioNet(str(root), download=False, quantization=0.0)
    frames = []
    for record_id, tt, vals, mask in pn.data:
        t = tt.detach().cpu().numpy()
        v = vals.detach().cpu().numpy()[:, 5:41]
        m = mask.detach().cpu().numpy()[:, 5:41]
        data = np.where(m > 0, v, np.nan)
        df = pd.DataFrame(data, index=t, columns=PHYSIONET_TS_COLS)
        df.index.name = "Time"
        df["RecordID"] = record_id
        frames.append(df.reset_index().set_index(["RecordID", "Time"]))
    return pd.concat(frames)


def ushcn_pt_to_dataframe(root: str | Path) -> pd.DataFrame:
    from data.loaders.ushcn import USHCN

    ds = USHCN(str(root))
    rows = []
    for record_id, tt, vals, mask in ds.data:
        t = tt.detach().cpu().numpy()
        v = vals.detach().cpu().numpy()
        m = mask.detach().cpu().numpy()
        for i in range(len(t)):
            row = {"ID": int(record_id), "Time": float(t[i])}
            for j, ch in enumerate(USHCN_CHANNELS):
                row[ch] = float(v[i, j]) if m[i, j] > 0 else np.nan
            rows.append(row)
    df = pd.DataFrame(rows)
    return df.set_index(["ID", "Time"]).sort_index()


def tsdm_physionet_cache_ready(proc_dir: Path) -> bool:
    for key in ("A", "B", "C"):
        if any(proc_dir.glob(f"Physionet2012-set-{key}*")):
            return True
    return False


def tsdm_ushcn_cache_ready(proc_dir: Path) -> bool:
    return any(proc_dir.glob("*.feather")) or any(proc_dir.glob("*.parquet"))


def tsdm_mimic_cache_ready(proc_dir: Path) -> bool:
    return (proc_dir / "timeseries.parquet").exists()


def kafnet_physionet_pt_ready(root: Path) -> bool:
    return all(
        pt_exists(root, f"set-{s}_0.0.pt") for s in ("a", "b", "c")
    )


def kafnet_ushcn_pt_ready(root: Path) -> bool:
    return pt_exists(root, "ushcn.pt")
