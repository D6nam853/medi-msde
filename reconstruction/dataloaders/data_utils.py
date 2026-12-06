import os
from torchvision import transforms


def get_transform(opt):
    normalize = transforms.Normalize((0.5,), (0.5,)) if opt.model['in_c'] == 1 else \
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

    transform = transforms.Compose([transforms.ToTensor(),
                                    normalize])
    return transform


# Repository root (this file is reconstruction/dataloaders/data_utils.py).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def get_data_root():
    """Dataset root: $MEDIANOMALY_DATA_ROOT, else MedIAnomaly-Data/ next to the repo."""
    return os.environ.get(
        "MEDIANOMALY_DATA_ROOT",
        os.path.join(os.path.dirname(REPO_ROOT), "MedIAnomaly-Data"),
    )


def get_experiment_root():
    """Baseline output root: $MEDIANOMALY_EXPERIMENT_ROOT, else Experiment/MedIAnomaly/ next to the repo."""
    return os.environ.get(
        "MEDIANOMALY_EXPERIMENT_ROOT",
        os.path.join(os.path.dirname(REPO_ROOT), "Experiment", "MedIAnomaly"),
    )


def get_data_path(dataset):
    data_root = get_data_root()
    if dataset == 'rsna':
        return os.path.join(data_root, "RSNA")
    elif dataset == 'vin':
        return os.path.join(data_root, "VinCXR")
    elif dataset == 'brain':
        return os.path.join(data_root, "BrainTumor")
    elif dataset == 'lag':
        return os.path.join(data_root, "LAG")
    elif dataset == 'brats':
        return os.path.join(data_root, "BraTS2021")
    elif dataset == 'c16':
        return os.path.join(data_root, "Camelyon16")
    elif dataset == 'oct':
        return os.path.join(os.path.expanduser("~"), "datasets", "OCT2017")
    elif dataset == 'colon':
        return os.path.join(os.path.expanduser("~"), "datasets", "Colon_AD_public")
    elif dataset == 'isic':
        return os.path.join(data_root, "ISIC2018_Task3")
    elif dataset == 'cpchild':
        return os.path.join(data_root, "CP-CHILD/CP-CHILD-A")
    else:
        raise Exception("Invalid dataset: {}".format(dataset))
