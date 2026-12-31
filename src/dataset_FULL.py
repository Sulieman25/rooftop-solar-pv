import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Augment only during training; validation and test are deterministic
def get_transforms(img_size=384, is_train=True):
    if is_train:
        return A.Compose([
            A.Resize(height=img_size, width=img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


class BDAPPVDataset(Dataset):
    def __init__(self, hf_split, transform=None):
        self.ds = hf_split
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        row = self.ds[idx]
        # Force RGB to handle both Google ('P') and IGN ('RGBA') modes safely
        img = np.array(row["image"].convert("RGB"))
        H, W, _ = img.shape

        # Handle negative samples with None masks safely by creating an all-zeros mask
        if row["mask"] is None:
            mask = np.zeros((H, W), dtype=np.float32)
        else:
            mask = np.array(row["mask"])
            if mask.ndim == 3:
                mask = mask[..., 0]
            mask = (mask > 0).astype(np.float32)

        if self.transform is not None:
            out = self.transform(image=img, mask=mask)
            img_t = out["image"]
            mask_t = out["mask"].unsqueeze(0).float()
        else:
            img_t = img
            mask_t = mask[None, ...]

        return img_t, mask_t
