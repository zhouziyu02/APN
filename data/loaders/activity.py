# Adapted from t-PatchGNN / KAFNet (Latent ODEs time-series-datasets)
import os

import torch
from torchvision.datasets.utils import download_url

from data.loaders.paths import pt_exists, resolve_pt_path


class PersonActivity(object):
    urls = [
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00196/ConfLongDemo_JSI.txt",
    ]

    tag_ids = [
        "010-000-024-033",
        "010-000-030-096",
        "020-000-033-111",
        "020-000-032-221",
    ]
    tag_dict = {k: i for i, k in enumerate(tag_ids)}

    label_names = [
        "walking", "falling", "lying down", "lying", "sitting down", "sitting",
        "standing up from lying", "on all fours", "sitting on the ground",
        "standing up from sitting", "standing up from sit on grnd",
    ]
    label_dict = {
        "walking": 0, "falling": 1, "lying": 2, "lying down": 2,
        "sitting": 3, "sitting down": 3, "standing up from lying": 4,
        "standing up from sitting": 4, "standing up from sit on grnd": 4,
        "on all fours": 5, "sitting on the ground": 6,
    }

    def __init__(
        self,
        root,
        download=True,
        reduce="average",
        n_samples=None,
        device=torch.device("cpu"),
    ):
        self.root = root
        self.reduce = reduce
        if download:
            self.download()
        if not self._check_exists():
            raise RuntimeError(
                f"Activity data not found under {self.processed_folder}. "
                "Place ConfLongDemo_JSI.txt in raw/ or use download=True."
            )
        map_loc = "cpu" if device == torch.device("cpu") else None
        self.data = torch.load(resolve_pt_path(self.root, self.data_file), map_location=map_loc)
        if n_samples is not None:
            self.data = self.data[:n_samples]

    def download(self):
        if self._check_exists():
            return
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        os.makedirs(self.raw_folder, exist_ok=True)
        os.makedirs(self.processed_folder, exist_ok=True)

        def save_record(records, record_id, tt, vals, mask, labels):
            tt_t = torch.tensor(tt).to(device)
            vals_t = torch.stack(vals).reshape(len(tt), -1)
            mask_t = torch.stack(mask).reshape(len(tt), -1)
            records.append((record_id, tt_t, vals_t, mask_t))

        for url in self.urls:
            filename = url.rpartition("/")[2]
            download_url(url, self.raw_folder, filename, None)
            print(f"Processing {filename}...")
            records = []
            for txtfile in os.listdir(self.raw_folder):
                if not txtfile.endswith(".txt"):
                    continue
                with open(os.path.join(self.raw_folder, txtfile)) as f:
                    lines = f.readlines()
                prev_time = -1
                tt, vals, mask, nobs, labels = [], [], [], [], []
                record_id = None
                first_tp = None
                for line in lines:
                    cur_record_id, tag_id, time, _date, val1, val2, val3, label = line.strip().split(",")
                    value_vec = torch.Tensor((float(val1), float(val2), float(val3))).to(device)
                    time = float(time)
                    if cur_record_id != record_id:
                        if record_id is not None:
                            save_record(records, record_id, tt, vals, mask, labels)
                        tt, vals, mask, nobs, labels = [], [], [], [], []
                        record_id = cur_record_id
                        tt = [torch.zeros(1).to(device)]
                        vals = [torch.zeros(len(self.tag_ids), 3).to(device)]
                        mask = [torch.zeros(len(self.tag_ids), 3).to(device)]
                        nobs = [torch.zeros(len(self.tag_ids)).to(device)]
                        labels = [torch.zeros(len(self.label_names)).to(device)]
                        first_tp = time
                        time = round((time - first_tp) / 10**4)
                        prev_time = time
                    else:
                        time = round((time - first_tp) / 10**4)
                    if time != prev_time:
                        tt.append(time)
                        vals.append(torch.zeros(len(self.tag_ids), 3).to(device))
                        mask.append(torch.zeros(len(self.tag_ids), 3).to(device))
                        nobs.append(torch.zeros(len(self.tag_ids)).to(device))
                        labels.append(torch.zeros(len(self.label_names)).to(device))
                        prev_time = time
                    if tag_id in self.tag_ids:
                        idx = self.tag_dict[tag_id]
                        n_obs = nobs[-1][idx]
                        if self.reduce == "average" and n_obs > 0:
                            vals[-1][idx] = (vals[-1][idx] * n_obs + value_vec) / (n_obs + 1)
                        else:
                            vals[-1][idx] = value_vec
                        mask[-1][idx] = 1
                        nobs[-1][idx] += 1
                if record_id is not None:
                    save_record(records, record_id, tt, vals, mask, labels)
            torch.save(records, os.path.join(self.processed_folder, "data.pt"))
        print("Done!")

    def _check_exists(self):
        return pt_exists(self.root, "data.pt")

    @property
    def raw_folder(self):
        return os.path.join(self.root, "raw")

    @property
    def processed_folder(self):
        return os.path.join(self.root, "processed")

    @property
    def data_file(self):
        return "data.pt"

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)
