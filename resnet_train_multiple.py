import os
#import ssl
import logging
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import timm
import pytorch_lightning as pl
from torchmetrics.classification import Accuracy
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, ConcatDataset

from PIL import UnidentifiedImageError, Image
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy

#import requests
#from huggingface_hub import configure_http_backend

# ---------------- SSL / HF bypass (your original setup) ----------------
#print("Attempting to disable SSL verification for Hugging Face Hub...")
#def backend_factory() -> requests.Session:
#    session = requests.Session()
#    session.verify = False  # Disables certificate verification
#    return session
#configure_http_backend(backend_factory=backend_factory)
#print("SSL verification for Hugging Face Hub should be disabled.")

# DANGER: This globally disables all SSL certificate checks.
# Highly insecure; keep only if your environment absolutely requires it.
#try:
#    _create_unverified_https_context = ssl._create_unverified_context
#except AttributeError:
#    pass
#else:
#    ssl._create_default_https_context = _create_unverified_https_context
# ----------------------------------------------------------------------


# -------------------------- Dataset -----------------------------------
# class CustomImageFolder(datasets.ImageFolder):
#     def __init__(self, root, transform=None):
#         super(CustomImageFolder, self).__init__(root, transform)

#         # Load invalid image paths from the log file
#         invalid_images = set()
#         if os.path.exists('invalid_images.log'):
#             with open('invalid_images.log', 'r') as f:
#                 for line in f:
#                     if 'Error loading image' in line:
#                         # Extract a path-like token from the log line
#                         # (kept close to your original logic)
#                         path_start = line.find("../data")
#                         if path_start == -1:
#                             # Fallback: after "image "
#                             path_start = line.find("image ")
#                             if path_start != -1:
#                                 path_start += len("image ")
#                         if path_start != -1:
#                             path_end = line.find(':', path_start)
#                             if path_end == -1:
#                                 path_end = len(line)
#                             invalid_path = line[path_start:path_end].strip()
#                             if invalid_path:
#                                 invalid_images.add(invalid_path)

#         # Filter out invalid images by index
#         self.valid_indices = []
#         for idx in tqdm(range(len(self.samples)), desc="Validating Images"):
#             image_path, _ = self.samples[idx]
#             if image_path not in invalid_images:
#                 self.valid_indices.append(idx)

#     def __getitem__(self, index):
#         start_index = index
#         while True:
#             valid_index = self.valid_indices[index]
#             try:
#                 return super(CustomImageFolder, self).__getitem__(valid_index)
#             except (OSError, UnidentifiedImageError) as e:
#                 with open("invalid_images.log", "a") as f:
#                     f.write(f"Error loading image {self.samples[valid_index][0]}: {e}\n")
#                 index = (index + 1) % len(self.valid_indices)
#                 if index == start_index:
#                     raise RuntimeError("All images are invalid or cannot be loaded.")

#     def __len__(self):
#         return len(self.valid_indices)

# -------------------------- Dataset -----------------------------------
from PIL import UnidentifiedImageError, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import os
from tqdm import tqdm
from torchvision import datasets

def _norm_path(p: str) -> str:
    # Normalize so comparisons/logging are consistent (handles symlinks & case)
    return os.path.normcase(os.path.realpath(p))

def _dataset_tag_from_root(root: str) -> str:
    """
    Return a stable tag for log naming so train/val share one file per generator.
    Assumes .../Gen_image/<GENERATOR>/<VERSION>/(train|val)
    Falls back gracefully if structure differs.
    """
    root = os.path.normpath(root)
    base = os.path.basename(root)                        # 'train' or 'val' (ideally)
    parent = os.path.basename(os.path.dirname(root))     # <VERSION> or something else
    grand = os.path.basename(os.path.dirname(os.path.dirname(root)))  # <GENERATOR> if layout matches
    # Prefer grand (generator) if it exists and base is train/val
    if base in ("train", "val") and grand:
        return grand
    # Fallback: use immediate parent
    return parent or os.path.basename(root)

class CustomImageFolder(datasets.ImageFolder):
    """
    - Skips unreadable images.
    - Uses a dataset-specific log (shared by train/val) to skip known-bad files before opening.
    - Caches new bad files in-memory for the rest of the run and logs them once.
    """
    def __init__(self, root, transform=None, show_progress=False, log_path=None):
        # dataset-specific log so train/val share the same file
        if log_path is None:
            tag = _dataset_tag_from_root(root)  # e.g., 'stable_diffusion'
            log_path = f"invalid_images_{tag}.log"

        self.log_path = log_path
        self._bad_cache = set()     # in-run bad files
        self._logged_bad = set()    # to avoid duplicate log lines
        invalid_from_log = set()

        # load known-bad files from previous runs
        if self.log_path and os.path.exists(self.log_path):
            with open(self.log_path, "r") as f:
                for line in f:
                    if "Error loading image " in line:
                        try:
                            path_part = line.split("Error loading image ", 1)[1]
                            path_str = path_part.split(":", 1)[0].strip()
                            if path_str:
                                invalid_from_log.add(_norm_path(path_str))
                        except Exception:
                            pass

        # store for the validity check
        self._invalid_from_log = invalid_from_log

        # IMPORTANT: pass the validity filter so base class drops known-bad files
        super().__init__(root, transform=transform, is_valid_file=self._is_valid_file)

        # (optional) build an index for fast skip in __getitem__
        self.valid_indices = list(range(len(self.samples)))

    def _is_valid_file(self, p: str) -> bool:
        np = _norm_path(p)
        # skip if it's in the log or was marked bad during this run
        return (np not in self._invalid_from_log) and (np not in self._bad_cache)

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, index):
        # bounded retry across this dataset
        n = len(self.valid_indices)
        attempts = 0

        while attempts < n:
            valid_index = self.valid_indices[index]
            path = self.samples[valid_index][0]
            np = _norm_path(path)

            # quick skip for in-run bads
            if np in self._bad_cache:
                index = (index + 1) % n
                attempts += 1
                continue

            try:
                return super(CustomImageFolder, self).__getitem__(valid_index)
            except (OSError, UnidentifiedImageError) as e:
                # mark bad for this run
                self._bad_cache.add(np)
                # append to dataset-specific log once
                if self.log_path and np not in self._logged_bad:
                    try:
                        with open(self.log_path, "a") as f:
                            f.write(f"Error loading image {np}: {e}\n")
                        self._logged_bad.add(np)
                    except Exception:
                        pass
                # try next
                index = (index + 1) % n
                attempts += 1

        raise RuntimeError("All images are invalid or cannot be loaded.")




# -------------------- Multi-dataset DataModule ------------------------
class ImageNetDataModuleMultiple(pl.LightningDataModule):
    def __init__(self, train_dirs, val_dirs, batch_size=32, num_workers=4):
        """
        Args:
            train_dirs (list): List of train directory paths.
            val_dirs (list): List of val directory paths.
        """
        super().__init__()
        self.train_dirs = train_dirs
        self.val_dirs = val_dirs
        self.batch_size = batch_size
        self.num_workers = num_workers
        self._built = False

        self.train_transforms = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        self.val_transforms = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def setup(self, stage=None):
        if self._built:              # <-- guard
            return
        # Train sets
        train_datasets = [
            CustomImageFolder(root=d, transform=self.train_transforms)
            for d in self.train_dirs
        ]
        self.train_dataset = ConcatDataset(train_datasets)

        # Val sets
        val_datasets = [
            CustomImageFolder(root=d, transform=self.val_transforms)
            for d in self.val_dirs
        ]
        self.val_dataset = ConcatDataset(val_datasets)

        

        # Calibration split (from concatenated train)
        calibration_samples = 1000
        train_size = len(self.train_dataset)
        if train_size <= calibration_samples:
            raise ValueError("Training dataset size must be larger than calibration_samples.")
        remaining_train_size = train_size - calibration_samples

        torch.manual_seed(42)
        self.remaining_train_dataset, self.calibration_dataset = random_split(
            self.train_dataset,
            [remaining_train_size, calibration_samples],
            generator=torch.Generator().manual_seed(42)
        )

        # Basic class sanity print from the first underlying dataset
        if hasattr(self.train_dataset, "datasets") and len(self.train_dataset.datasets) > 0:
            print("Training Classes:", self.train_dataset.datasets[0].classes)
        if hasattr(self.val_dataset, "datasets") and len(self.val_dataset.datasets) > 0:
            print("Validation Classes:", self.val_dataset.datasets[0].classes)
        self._built = True  

    def train_dataloader(self):
        kwargs = dict(
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            drop_last=True,
        )
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = 4
        return DataLoader(self.remaining_train_dataset, **kwargs)

    def val_dataloader(self):
        kwargs = dict(
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            drop_last=False,
        )
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = 4
        return DataLoader(self.val_dataset, **kwargs)

    def calibration_dataloader(self):
        kwargs = dict(
            batch_size=64,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            drop_last=False,
        )
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = 4
        return DataLoader(self.calibration_dataset, **kwargs)


# -------------------------- Model -------------------------------------
class CustomResNet50(pl.LightningModule):
    def __init__(self, num_classes):
        super().__init__()
        self.base_model = timm.create_model('resnet50', pretrained=True)
        self.base_model.reset_classifier(0)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1)
        )

        self.criterion = nn.BCEWithLogitsLoss()
        self.train_accuracy = Accuracy(task='binary')
        self.val_accuracy = Accuracy(task='binary')

    def forward(self, x):
        x = self.base_model.forward_features(x)  # [B, 2048, 7, 7]
        x = self.global_pool(x)                  # [B, 2048, 1, 1]
        x = self.classifier(x)                   # [B, 1]
        return x

    def training_step(self, batch, batch_idx):
        inputs, labels = batch
        outputs = self(inputs).squeeze(-1)  # [B]
        loss = self.criterion(outputs, labels.float())
        acc = self.train_accuracy(torch.sigmoid(outputs), labels.int())
        self.log('train_loss', loss, prog_bar=True, on_epoch=True)
        self.log('train_acc', acc, prog_bar=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        inputs, labels = batch
        outputs = self(inputs).squeeze(-1)  # [B]
        loss = self.criterion(outputs, labels.float())
        acc = self.val_accuracy(torch.sigmoid(outputs), labels.int())
        self.log('val_loss', loss, prog_bar=True, on_epoch=True)
        self.log('val_acc', acc, prog_bar=True, on_epoch=True)

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=0.001)


# --------------------------- Main -------------------------------------
if __name__ == "__main__":
    # DDP environment (your original)
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'

    # Define all datasets (must have identical class folder names)
    train_dirs = [
        "/mnt/FAST_STORE/Gen_image/stable_diffusion/imagenet_ai_0424_sdv5/train",
        "/mnt/FAST_STORE/Gen_image/vqdm/imagenet_ai_0419_vqdm/train",
        "/mnt/FAST_STORE/Gen_image/midjourney/imagenet_midjourney/train",
        "/mnt/FAST_STORE/Gen_image/glide/imagenet_glide/train",
        "/mnt/FAST_STORE/Gen_image/BIGGAN/imagenet_ai_0419_biggan/train",
    ]
    val_dirs = [
        "/mnt/FAST_STORE/Gen_image/stable_diffusion/imagenet_ai_0424_sdv5/val",
        "/mnt/FAST_STORE/Gen_image/vqdm/imagenet_ai_0419_vqdm/val",
        "/mnt/FAST_STORE/Gen_image/midjourney/imagenet_midjourney/val",
        "/mnt/FAST_STORE/Gen_image/glide/imagenet_glide/val",
        "/mnt/FAST_STORE/Gen_image/BIGGAN/imagenet_ai_0419_biggan/val",
    ]

    # Data module (multi-dataset)
    data_module = ImageNetDataModuleMultiple(
        train_dirs=train_dirs,
        val_dirs=val_dirs,
        batch_size=100,                     # keep power-of-two-ish batch
        num_workers=os.cpu_count() // 2
    )

    # Instantiate model; assume identical class folders in all datasets
    num_classes = len(datasets.ImageFolder(root=train_dirs[0]).classes)
    model = CustomResNet50(num_classes=num_classes)

    # Logger & checkpoints (your original logic)
    logger = TensorBoardLogger('tb_logs', name='my_model_mid')
    checkpoint_callback = ModelCheckpoint(
        save_top_k=-1,                 # Save all epoch-end checkpoints
        every_n_epochs=30,             # Save every 10 epochs
        dirpath='../checkpoints/',     # Where to save
        filename='multiple_resnet50-{epoch:02d}',
        save_weights_only=False,
    )

    checkpoint_path = None  # or path to an existing checkpoint

    # Trainer
    trainer = pl.Trainer(
        max_epochs=100,
        devices=1,
        accelerator='gpu',
        strategy=DDPStrategy(find_unused_parameters=False, process_group_backend='gloo'),
        logger=logger,
        callbacks=[checkpoint_callback]
    )

    print("Starting multi-dataset training...")
    trainer.fit(model, data_module, ckpt_path=checkpoint_path)
    print("Training complete.")
