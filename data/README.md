# Irregular forecasting datasets (KAFNet-style layout)

Place raw files under each folder. Processed `.pt` files may sit in **`processed/`** or directly under **`data/<name>/`** (e.g. `data/mimic/mimic.pt`).

**Training splits, `seq_len` / `pred_len`, and tsdm encoders are unchanged** from the original APN benchmark.

## Layout

```
data/
├── physionet/
│   ├── raw/          # set-a.tar.gz, set-b.tar.gz, set-c.tar.gz
│   └── processed/    # set-a_0.0.pt, set-b_0.0.pt, set-c_0.0.pt (auto)
├── mimic/
│   ├── raw/          # complete_tensor.csv (required for MIMIC training)
│   ├── mimic.pt      # optional KAFNet cache (root or processed/)
│   └── processed/    # tsdm parquet (auto from complete_tensor.csv)
├── ushcn/
│   ├── raw/          # small_chunked_sporadic.csv
│   └── processed/
└── activity/
    ├── raw/          # ConfLongDemo_JSI.txt
    └── processed/    # data.pt (auto)
```

## Raw file sources

| Dataset | Raw file | Notes |
|---------|----------|--------|
| PhysioNet | `set-{a,b,c}.tar.gz` | [PhysioNet 2012](https://physionet.org/content/challenge-2012/1.0.0/) |
| MIMIC | `complete_tensor.csv` | [gru_ode_bayes MIMIC prep](https://github.com/edebrouwer/gru_ode_bayes/tree/master/data_preproc/MIMIC) |
| USHCN | `small_chunked_sporadic.csv` | Same as GRU-ODE-Bayes / t-PatchGNN |
| Activity | `ConfLongDemo_JSI.txt` | UCI Human Activity |

Optional: `data/mimic/raw/full_dataset.csv` (KAFNet layout) can be converted to `mimic.pt` but **does not** replace `complete_tensor.csv` for APN’s MIMIC task.

## CLI

`--dataset_name` accepts `P12`, `physionet`, `MIMIC_III`, `mimic`, `USHCN`, `ushcn`, `HumanActivity`, `activity`.
If `--dataset_root_path` is omitted, defaults to `data/<folder>/` above.
