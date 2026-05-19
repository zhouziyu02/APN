"""Task factories: prefer tsdm parquet cache, else build from local ``.pt`` files."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import pandas as pd

from data.data_provider.pt_bridge import (
    kafnet_physionet_pt_ready,
    kafnet_ushcn_pt_ready,
    physionet_pt_to_dataframe,
    tsdm_mimic_cache_ready,
    tsdm_physionet_cache_ready,
    tsdm_ushcn_cache_ready,
    ushcn_pt_to_dataframe,
)
from data.dependencies.tsdm.tasks.P12 import Physionet2012
from data.dependencies.tsdm.tasks.mimic_iii_debrouwer2019 import MIMIC_III_DeBrouwer2019
from data.dependencies.tsdm.tasks.ushcn_debrouwer2019 import USHCN_DeBrouwer2019
from utils.globals import logger


class Physionet2012Local(Physionet2012):
    def __init__(self, root: str, seq_len: float, pred_len: int, num_folds: int = 1):
        self._local_root = Path(root)
        super().__init__(normalize_time=True, seq_len=seq_len, pred_len=pred_len, num_folds=num_folds)

    @cached_property
    def dataset(self) -> pd.DataFrame:
        proc = self._local_root / "processed"
        if tsdm_physionet_cache_ready(proc):
            return super().dataset
        if not kafnet_physionet_pt_ready(self._local_root):
            raise FileNotFoundError(
                f"No PhysioNet cache under {self._local_root}. "
                "Expected processed/set-{{a,b,c}}_0.0.pt or tsdm parquet in processed/."
            )
        logger.info("Loading PhysioNet from KAFNet .pt caches (processed/ or root).")
        ts = physionet_pt_to_dataframe(self._local_root)
        self.encoder.fit(ts)
        ts = self.encoder.encode(ts)
        index_encoder = self.encoder.index_encoders["Time"]
        self.observation_time /= index_encoder.param.xmax + 1  # type: ignore[union-attr]
        ts = ts[(-5 < ts) & (ts < 5)]
        return ts.dropna(axis=1, how="all").copy()


class USHCN_DeBrouwer2019Local(USHCN_DeBrouwer2019):
    def __init__(self, root: str, seq_len: float, pred_len: int, num_folds: int = 1):
        self._local_root = Path(root)
        super().__init__(normalize_time=True, seq_len=seq_len, pred_len=pred_len, num_folds=num_folds)

    @cached_property
    def dataset(self) -> pd.DataFrame:
        proc = self._local_root / "processed"
        if tsdm_ushcn_cache_ready(proc):
            return super().dataset
        if not kafnet_ushcn_pt_ready(self._local_root):
            raise FileNotFoundError(
                f"No USHCN cache under {self._local_root}. "
                "Expected processed/ushcn.pt or raw/small_chunked_sporadic.csv."
            )
        logger.info("Loading USHCN from KAFNet ushcn.pt (processed/ or root).")
        ts = ushcn_pt_to_dataframe(self._local_root)
        if self.normalize_time:
            ts = ts.reset_index()
            t_max = ts["Time"].max()
            self.observation_time /= t_max
            ts["Time"] /= t_max
            ts = ts.set_index(["ID", "Time"])
        return ts.dropna(axis=1, how="all").copy()


def build_physionet_task(root: str, seq_len: int, pred_len: int) -> Physionet2012:
    proc = Path(root) / "processed"
    if tsdm_physionet_cache_ready(proc) or not kafnet_physionet_pt_ready(root):
        return Physionet2012(seq_len=seq_len - 0.5, pred_len=pred_len, num_folds=1)
    return Physionet2012Local(root, seq_len=seq_len - 0.5, pred_len=pred_len, num_folds=1)


def build_ushcn_task(root: str, seq_len: int, pred_len: int) -> USHCN_DeBrouwer2019:
    proc = Path(root) / "processed"
    raw_csv = Path(root) / "raw" / "small_chunked_sporadic.csv"
    if tsdm_ushcn_cache_ready(proc) or raw_csv.is_file():
        return USHCN_DeBrouwer2019(seq_len=seq_len - 0.5, pred_len=pred_len, num_folds=1)
    if kafnet_ushcn_pt_ready(root):
        return USHCN_DeBrouwer2019Local(root, seq_len=seq_len - 0.5, pred_len=pred_len, num_folds=1)
    return USHCN_DeBrouwer2019(seq_len=seq_len - 0.5, pred_len=pred_len, num_folds=1)


def build_mimic_task(root: str, seq_len: int, pred_len: int) -> MIMIC_III_DeBrouwer2019:
    proc = Path(root) / "processed"
    raw_csv = Path(root) / "raw" / "complete_tensor.csv"
    if not tsdm_mimic_cache_ready(proc) and not raw_csv.is_file():
        from data.loaders.paths import pt_exists

        if pt_exists(root, "mimic.pt"):
            raise FileNotFoundError(
                "Found mimic.pt (KAFNet format) but MIMIC training needs "
                "data/mimic/raw/complete_tensor.csv (gru_ode_bayes). "
                "Place complete_tensor.csv in raw/ and re-run."
            )
    return MIMIC_III_DeBrouwer2019(seq_len=seq_len - 0.5, pred_len=pred_len, num_folds=1)
