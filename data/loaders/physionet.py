# Adapted from t-PatchGNN / KAFNet (https://github.com/usail-hkust/t-PatchGNN)
import os
import tarfile

import torch
from torchvision.datasets.utils import download_url

from data.loaders.paths import pt_exists, resolve_pt_path


class PhysioNet(object):
    urls = [
        "https://physionet.org/files/challenge-2012/1.0.0/set-a.tar.gz?download",
        "https://physionet.org/files/challenge-2012/1.0.0/set-b.tar.gz?download",
        "https://physionet.org/files/challenge-2012/1.0.0/set-c.tar.gz?download",
    ]

    params = [
        "Age", "Gender", "Height", "ICUType", "Weight", "Albumin", "ALP", "ALT", "AST", "Bilirubin", "BUN",
        "Cholesterol", "Creatinine", "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT", "HR", "K", "Lactate", "Mg",
        "MAP", "MechVent", "Na", "NIDiasABP", "NIMAP", "NISysABP", "PaCO2", "PaO2", "pH", "Platelets", "RespRate",
        "SaO2", "SysABP", "Temp", "TroponinI", "TroponinT", "Urine", "WBC",
    ]
    params_dict = {k: i for i, k in enumerate(params)}

    def __init__(
        self,
        root,
        download=False,
        quantization=None,
        n_samples=None,
        device=torch.device("cpu"),
    ):
        self.root = root
        self.reduce = "average"
        self.quantization = quantization
        self.device = device

        if download:
            self.download()

        if not self._check_exists():
            raise RuntimeError(
                f"PhysioNet processed files not found under {self.processed_folder}. "
                "Place set-a/b/c .tar.gz under raw/ and run with download=True, or copy pre-built .pt files."
            )

        map_loc = "cpu" if device == torch.device("cpu") else None
        data_a = torch.load(resolve_pt_path(self.root, self.set_a), map_location=map_loc)
        data_b = torch.load(resolve_pt_path(self.root, self.set_b), map_location=map_loc)
        data_c = torch.load(resolve_pt_path(self.root, self.set_c), map_location=map_loc)
        self.data = data_a + data_b + data_c

        if n_samples is not None:
            self.data = self.data[:n_samples]

    def download(self):
        if self._check_exists():
            return

        os.makedirs(self.raw_folder, exist_ok=True)
        os.makedirs(self.processed_folder, exist_ok=True)

        for url in self.urls:
            filename = url.rpartition("/")[2]
            download_url(url, self.raw_folder, filename, None)
            tar = tarfile.open(os.path.join(self.raw_folder, filename), "r:gz")
            tar.extractall(self.raw_folder)
            tar.close()

            print(f"Processing {filename}...")
            dirname = os.path.join(self.raw_folder, filename.split(".")[0])
            patients = []
            for txtfile in os.listdir(dirname):
                record_id = txtfile.split(".")[0]
                with open(os.path.join(dirname, txtfile)) as f:
                    lines = f.readlines()
                    prev_time = 0.0
                    tt = [0.0]
                    vals = [torch.zeros(len(self.params))]
                    mask = [torch.zeros(len(self.params))]
                    nobs = [torch.zeros(len(self.params))]
                    for line in lines[1:]:
                        time, param, val = line.split(",")
                        time = float(time.split(":")[0]) + float(time.split(":")[1]) / 60.0
                        if self.quantization not in (None, 0):
                            time = round(time / self.quantization) * self.quantization
                        if time != prev_time:
                            tt.append(time)
                            vals.append(torch.zeros(len(self.params)))
                            mask.append(torch.zeros(len(self.params)))
                            nobs.append(torch.zeros(len(self.params)))
                            prev_time = time
                        if param in self.params_dict:
                            idx = self.params_dict[param]
                            n_observations = nobs[-1][idx]
                            if self.reduce == "average" and n_observations > 0:
                                prev_val = vals[-1][idx]
                                vals[-1][idx] = (prev_val * n_observations + float(val)) / (n_observations + 1)
                            else:
                                vals[-1][idx] = float(val)
                            mask[-1][idx] = 1
                            nobs[-1][idx] += 1
                    tt_t = torch.tensor(tt).float()
                    vals_t = torch.stack(vals).float()
                    mask_t = torch.stack(mask).float()
                    patients.append((record_id, tt_t, vals_t, mask_t))

            torch.save(
                patients,
                os.path.join(self.processed_folder, filename.split(".")[0] + f"_{self.quantization}.pt"),
            )
        print("Done!")

    def _check_exists(self):
        return all(
            pt_exists(self.root, f"set-{s}_{self.quantization}.pt") for s in ("a", "b", "c")
        )

    @property
    def raw_folder(self):
        return os.path.join(self.root, "raw")

    @property
    def processed_folder(self):
        return os.path.join(self.root, "processed")

    @property
    def set_a(self):
        return f"set-a_{self.quantization}.pt"

    @property
    def set_b(self):
        return f"set-b_{self.quantization}.pt"

    @property
    def set_c(self):
        return f"set-c_{self.quantization}.pt"

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        return (
            f"PhysioNet(n={len(self)}, root={self.root}, quantization={self.quantization})"
        )
