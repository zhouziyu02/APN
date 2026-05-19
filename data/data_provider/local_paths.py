"""Route tsdm dataset I/O to project-local ``data/<name>/raw`` and ``processed`` folders."""

from __future__ import annotations

from pathlib import Path

from utils.globals import logger

# CLI dataset_name -> folder under data/
DATASET_FOLDER_NAMES: dict[str, str] = {
    "physionet": "physionet",
    "P12": "physionet",
    "mimic": "mimic",
    "MIMIC_III": "mimic",
    "MIMIC_IV": "mimic",
    "ushcn": "ushcn",
    "USHCN": "ushcn",
    "activity": "activity",
    "HumanActivity": "activity",
}


def default_dataset_root(dataset_name: str) -> str:
    folder = DATASET_FOLDER_NAMES.get(dataset_name, dataset_name)
    return str(Path("data") / folder)


def resolve_dataset_root(dataset_name: str, dataset_root_path: str | None) -> Path:
    root = Path(dataset_root_path or default_dataset_root(dataset_name))
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "processed").mkdir(parents=True, exist_ok=True)
    return root


def configure_tsdm_local_dirs(dataset_name: str, root: Path) -> None:
    """Point tsdm dataset classes at ``root/raw`` and ``root/processed``."""
    raw_dir = root / "raw"
    proc_dir = root / "processed"
    folder = DATASET_FOLDER_NAMES.get(dataset_name, dataset_name)

    if folder == "physionet":
        from data.dependencies.tsdm.datasets.physionet2012 import Physionet2012

        Physionet2012.RAWDATA_DIR = raw_dir
        Physionet2012.DATASET_DIR = proc_dir
        logger.debug(f"Physionet2012 RAWDATA_DIR={raw_dir} DATASET_DIR={proc_dir}")

    elif folder == "mimic":
        from data.dependencies.tsdm.datasets.mimic_iii_debrouwer2019 import MIMIC_III_DeBrouwer2019

        MIMIC_III_DeBrouwer2019.RAWDATA_DIR = raw_dir
        MIMIC_III_DeBrouwer2019.DATASET_DIR = proc_dir
        csv = raw_dir / "complete_tensor.csv"
        if not csv.exists() and (raw_dir / "full_dataset.csv").exists():
            logger.warning(
                "Found full_dataset.csv (KAFNet layout) but APN training expects "
                "complete_tensor.csv from gru_ode_bayes preprocessing. "
                "Place complete_tensor.csv in data/mimic/raw/ to match the paper setting."
            )

    elif folder == "ushcn":
        from data.dependencies.tsdm.datasets.ushcn_debrouwer2019 import USHCN_DeBrouwer2019

        USHCN_DeBrouwer2019.RAWDATA_DIR = raw_dir
        USHCN_DeBrouwer2019.DATASET_DIR = proc_dir
        expected = raw_dir / "small_chunked_sporadic.csv"
        if not expected.exists():
            logger.warning(f"Missing USHCN raw file: {expected}")

    else:
        raise ValueError(f"configure_tsdm_local_dirs does not support {dataset_name}")


def ensure_kafnet_processed(
    dataset_name: str,
    root: Path,
    *,
    download: bool = False,
    quantization: float = 0.0,
) -> None:
    """Build ``processed/*.pt`` from ``raw/`` using KAFNet loaders when needed."""
    folder = DATASET_FOLDER_NAMES.get(dataset_name, dataset_name)
    device = __import__("torch").device("cpu")

    if folder == "physionet":
        from data.loaders.physionet import PhysioNet

        PhysioNet(str(root), download=download, quantization=quantization, device=device)
    elif folder == "mimic":
        from data.loaders.mimic import MIMIC
        from data.loaders.paths import pt_exists

        if pt_exists(root, "mimic.pt"):
            return
        if (root / "raw" / "full_dataset.csv").exists():
            MIMIC(str(root), device=device)
    elif folder == "ushcn":
        from data.loaders.ushcn import USHCN

        USHCN(str(root), device=device)
    elif folder == "activity":
        from data.loaders.activity import PersonActivity

        PersonActivity(str(root), download=download, device=device)
