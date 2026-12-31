# -*- coding: utf-8 -*-
"""
数据集与数据加载器：把划分后的数据转换为 PyTorch Dataset / DataLoader。
支持在训练阶段在线数据增强（随机水平翻转、随机旋转、亮度/对比度扰动、随机擦除等）。
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from core.config import IMG_SIZE, NUM_CLASSES, EMOTION_MAP, DEFAULT_HPARAMS


class FER2013Dataset(Dataset):
    """将 (X, y) numpy 数组包装为 PyTorch Dataset，可选在线增强 transform。"""

    def __init__(self, X, y, transform=None, dataset_type="train"):
        assert len(X) == len(y)
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.transform = transform
        self.type = dataset_type

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        img = self.X[idx]                       # (48, 48) float [0,1]
        img = torch.from_numpy(img).unsqueeze(0)  # (1, 48, 48)
        label = self.y[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class ComposedTrainTransform:
    """
    在线训练增强（torchvision.transforms v2 风格，手动实现以兼容无 torchvision 扩展）。
    组合：水平翻转、小角度旋转、平移、亮度扰动、随机擦除。
    """
    def __init__(self, flip=0.5, rotation=10, translate=3, brightness=0.2,
                 cutout=0.3, cutout_size=6):
        self.p_flip = flip
        self.rot = rotation
        self.tr = translate
        self.bright = brightness
        self.p_cutout = cutout
        self.cutout_size = cutout_size

    def __call__(self, img):
        from torchvision import transforms as T
        # 水平翻转（随机）
        if self.p_flip > 0 and np.random.rand() < self.p_flip:
            img = T.functional.hflip(img)
        # 随机仿射：小角度旋转 + 平移（保证像素落在图内）
        if self.rot > 0 or self.tr > 0:
            angle = np.random.uniform(-self.rot, self.rot)
            dx = np.random.uniform(-self.tr, self.tr)
            dy = np.random.uniform(-self.tr, self.tr)
            img = T.functional.affine(
                img, angle=angle, translate=(dx, dy),
                scale=1.0, shear=0,
                interpolation=T.InterpolationMode.BILINEAR,
                fill=0)
        # 亮度扰动
        if self.bright > 0 and np.random.rand() < 0.5:
            factor = np.random.uniform(1 - self.bright, 1 + self.bright)
            img = T.functional.adjust_brightness(img, factor)
        # 随机擦除（Cutout）
        if self.p_cutout > 0 and np.random.rand() < self.p_cutout:
            img = self._cutout(img)
        return img

    @staticmethod
    def _cutout(img):
        import torch
        h, w = img.shape[-2:]
        s = int(np.random.uniform(1, min(6, h, w) + 1))
        y = np.random.randint(0, max(1, h - s + 1))
        x = np.random.randint(0, max(1, w - s + 1))
        mask = torch.ones_like(img)
        # img 布局为 (C, H, W)；在 H,W 上置零
        mask[:, y:y + s, x:x + s] = 0
        return img * mask


def build_loaders(train_data, val_data, test_data, batch_size=64, num_workers=0,
                  augment=True, seed=42):
    """
    由划分数据构建三个 DataLoader。
    train_data/val_data/test_data 为 (X, y) numpy 元组。
    """
    torch.manual_seed(seed)
    train_transform = ComposedTrainTransform() if augment else None
    train_ds = FER2013Dataset(*train_data, transform=train_transform, dataset_type="train")
    val_ds = FER2013Dataset(*val_data, dataset_type="val")
    test_ds = FER2013Dataset(*test_data, dataset_type="test")

    def _dl(ds, shuffle):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, drop_last=False)

    return (_dl(train_ds, True), _dl(val_ds, False), _dl(test_ds, False))
