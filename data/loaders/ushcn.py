# Adapted from t-PatchGNN / KAFNet
import os

import pandas as pd
import torch

from data.loaders.paths import pt_exists, resolve_pt_path


class USHCN(object):
    """Build ``processed/ushcn.pt`` from ``raw/small_chunked_sporadic.csv``."""

    def __init__(self, root, n_samples=None, device=torch.device("cpu")):
        self.root = root
        self.device = device
        self.process()
        map_loc = "cpu" if device == torch.device("cpu") else None
        self.data = torch.load(resolve_pt_path(self.root, "ushcn.pt"), map_location=map_loc)
        if n_samples is not None:
            self.data = self.data[:n_samples]

    def process(self):
        if self._check_exists():
            return

        filename = os.path.join(self.raw_folder, "small_chunked_sporadic.csv")
        if not os.path.exists(filename):
            return

        os.makedirs(self.processed_folder, exist_ok=True)
        print(f"Processing {filename}...")
        full_data = pd.read_csv(filename, index_col=0)
        full_data.index = full_data.index.astype("int32")
        value_cols = [c for c in full_data.columns if c.startswith("Value")]
        mask_cols = ["Mask" + x[5:] for x in value_cols]
        entities = []
        for record_id, data in full_data.groupby(level=0):
            tt = torch.tensor(data["Time"].values).float() * (48.0 / 200.0)
            sorted_inds = tt.argsort()
            vals = torch.tensor(data[value_cols].values).float()[sorted_inds]
            mask = torch.tensor(data[mask_cols].values).float()[sorted_inds]
            entities.append((record_id, tt[sorted_inds], vals, mask))
        torch.save(entities, os.path.join(self.processed_folder, "ushcn.pt"))
        print(f"Saved {len(entities)} records.")

    def _check_exists(self):
        return pt_exists(self.root, "ushcn.pt")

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
