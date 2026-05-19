# Adapted from t-PatchGNN / KAFNet
import os

import pandas as pd
import torch

from data.loaders.paths import pt_exists, resolve_pt_path


class MIMIC(object):
    """Build ``processed/mimic.pt`` from ``raw/full_dataset.csv`` (KAFNet layout)."""

    def __init__(self, root, n_samples=None, device=torch.device("cpu")):
        self.root = root
        self.device = device
        self.process()
        map_loc = "cpu" if device == torch.device("cpu") else None
        self.data = torch.load(resolve_pt_path(self.root, "mimic.pt"), map_location=map_loc)
        if n_samples is not None:
            self.data = self.data[:n_samples]

    def process(self):
        if self._check_exists():
            return

        filename = os.path.join(self.raw_folder, "full_dataset.csv")
        if not os.path.exists(filename):
            return

        os.makedirs(self.processed_folder, exist_ok=True)
        print(f"Processing {filename}...")
        full_data = pd.read_csv(filename, index_col=0)
        patients = []
        value_cols = [c for c in full_data.columns if c.startswith("Value")]
        mask_cols = ["Mask" + x[5:] for x in value_cols]
        for record_id, data in full_data.groupby(level=0):
            tt = torch.tensor(data["Time"].values).float() / 60.0
            vals = torch.tensor(data[value_cols].values).float()
            mask = torch.tensor(data[mask_cols].values).float()
            patients.append((record_id, tt, vals, mask))
        torch.save(patients, os.path.join(self.processed_folder, "mimic.pt"))
        print(f"Saved {len(patients)} records.")

    def _check_exists(self):
        return pt_exists(self.root, "mimic.pt")

    @property
    def raw_folder(self):
        return os.path.join(self.root, "raw")

    @property
    def processed_folder(self):
        return os.path.join(self.root, "processed")

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)
