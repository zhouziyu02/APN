import importlib

from torch.utils.data import Dataset, DataLoader
from utils.ExpConfigs import ExpConfigs
from data.data_provider.local_paths import default_dataset_root

# CLI name -> Python module under datasets/
DATASET_MODULE_ALIASES: dict[str, str] = {
    "physionet": "physionet",
    "mimic": "mimic",
    "ushcn": "ushcn",
    "activity": "activity",
    "P12": "P12",
    "MIMIC_III": "MIMIC_III",
    "MIMIC_IV": "MIMIC_III",
    "USHCN": "USHCN",
    "HumanActivity": "HumanActivity",
}

IRREGULAR_DATASETS = set(DATASET_MODULE_ALIASES.keys())


def data_provider(configs: ExpConfigs, flag: str, shuffle_flag: bool = None, drop_last: bool = None) -> tuple[Dataset, DataLoader]:
    '''
    - flag: "train", "val", "test", "test_all"
    - shuffle_flag: In rare cases, it can be manually overwrite.
    - drop_last: In rare cases, it can be manually overwrite.
    '''
    # backward compatibility
    assert not (shuffle_flag or drop_last), "Please use --train_val_loader_shuffle 0/1 and --train_val_loader_drop_last 0/1 to set shuffle_flag and drop_last for train/val dataloader instead."
    if configs.dataset_name in IRREGULAR_DATASETS and not configs.dataset_root_path:
        configs.dataset_root_path = default_dataset_root(configs.dataset_name)

    module_name = DATASET_MODULE_ALIASES.get(configs.dataset_name, configs.dataset_name)
    dataset_module = importlib.import_module(f"data.data_provider.datasets.{module_name}")
    Data = dataset_module.Data

    # try to load custom collate_fn for the dataset, if present
    try:
        collate_fn = getattr(dataset_module, configs.collate_fn)
    except:
        collate_fn = None

    if flag in ["test", "test_all"]:
        shuffle_flag = False
        drop_last = False
        batch_size = configs.batch_size
    else:
        shuffle_flag = configs.train_val_loader_shuffle or True
        drop_last = configs.train_val_loader_drop_last or True
        batch_size = configs.batch_size

    data_set: Dataset = Data(
        configs=configs,
        flag=flag,
        # DEBUG: temporal change
        # **configs._asdict()
    )
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=configs.num_workers,
        drop_last=drop_last,
        collate_fn=collate_fn
    )
    return data_set, data_loader
