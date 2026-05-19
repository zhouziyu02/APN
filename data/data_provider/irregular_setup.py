"""Shared setup: local ``data/<dataset>/`` layout + unchanged APN/tsdm training logic."""

from __future__ import annotations

from utils.ExpConfigs import ExpConfigs
from data.data_provider.local_paths import (
    configure_tsdm_local_dirs,
    default_dataset_root,
    ensure_kafnet_processed,
    resolve_dataset_root,
)


def prepare_local_irregular_data(configs: ExpConfigs, dataset_key: str) -> None:
    """Configure paths and optional KAFNet-style preprocessing before building tasks."""
    root = resolve_dataset_root(
        dataset_key,
        configs.dataset_root_path or default_dataset_root(dataset_key),
    )
    configs.dataset_root_path = str(root)

    if dataset_key in ("physionet", "P12"):
        configure_tsdm_local_dirs("physionet", root)
        ensure_kafnet_processed("physionet", root, download=False, quantization=0.0)
    elif dataset_key in ("mimic", "MIMIC_III", "MIMIC_IV"):
        configure_tsdm_local_dirs("mimic", root)
    elif dataset_key in ("ushcn", "USHCN"):
        configure_tsdm_local_dirs("ushcn", root)
        ensure_kafnet_processed("ushcn", root)
    elif dataset_key in ("activity", "HumanActivity"):
        ensure_kafnet_processed("activity", root, download=False)
