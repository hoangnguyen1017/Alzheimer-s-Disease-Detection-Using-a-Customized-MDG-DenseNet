import os
import io
import random
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T

TARGET_SIZE = (128, 128)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def bytes_to_pixels(b: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(b)).convert("L")
    img = img.resize(TARGET_SIZE, Image.BILINEAR)
    return np.array(img, dtype=np.uint8)


def extract_bytes(blob):
    if isinstance(blob, dict):
        for key in ("bytes", "data", "image"):
            if key in blob and isinstance(blob[key], (bytes, bytearray)):
                return blob[key]
        for v in blob.values():
            if isinstance(v, (bytes, bytearray)):
                return v
        raise TypeError(f"No bytes found in dict payload: {list(blob.keys())}")
    return blob

class MRIDataset(Dataset):
    def __init__(self, df, image_size=128, augment=False):
        self.df = df.reset_index(drop=True)
        self.augment = augment
        self.image_size = image_size

        self.mean = 76.0
        self.std = 7.5

        self.normalize = T.Normalize(
            mean=[self.mean / 255.0],
            std=[self.std / 255.0],
        )

        self.basic_transform = T.Compose([
            T.ToPILImage(mode="L"),
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            self.normalize,
        ])

        self.aug_transform = T.Compose([
            T.ToPILImage(mode="L"),
            T.RandomRotation(5, fill=0),
            T.RandomHorizontalFlip(p=0.3),
            T.RandomAdjustSharpness(1.1, p=0.15),
            T.RandomAutocontrast(p=0.1),
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            self.normalize,
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img = self.df.loc[idx, "image"].astype(np.float32)
        label = int(self.df.loc[idx, "label"])

        p1, p99 = np.percentile(img, (1, 99))
        img = np.clip(img, p1, p99).astype(np.uint8)

        if self.augment:
            img = self.aug_transform(img)
        else:
            img = self.basic_transform(img)

        return img, label

def prepare_data():
    train_df = pd.read_parquet("train.parquet")
    test_df  = pd.read_parquet("test.parquet")

    train_df["image"] = train_df["image"].apply(
        lambda blob: bytes_to_pixels(extract_bytes(blob))
    )

    test_df["image"] = test_df["image"].apply(
        lambda blob: bytes_to_pixels(extract_bytes(blob))
    )

    train_val_df, test_df_split = train_test_split(
        train_df,
        test_size=0.15,
        stratify=train_df["label"],
        random_state=SEED,
    )

    train_df_split, val_df_split = train_test_split(
        train_val_df,
        test_size=0.15,
        stratify=train_val_df["label"],
        random_state=SEED,
    )

    return train_df_split, val_df_split, test_df_split
