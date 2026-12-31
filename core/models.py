# -*- coding: utf-8 -*-
"""
模型模块：提供三种可训练网络
  - CustomCNN   自定义 CNN（满足大作业"自定义CNN"要求，轻量，4GB 显存轻松运行）
  - VGGFace     面向人脸表情的紧凑 VGG 变体（VGG-Face，参数适量）
  - ResNet18    现成 ResNet18 微调（torchvision）
并提供：模型工厂、参数统计、结构可视化、断点状态读取、ONNX 导出。
"""
import os
import torch
import torch.nn as nn
import torchvision.models as tv_models

from core.config import NUM_CLASSES, IMG_SIZE, EMOTIONS, CHECKPOINT_DIR

MODEL_CHOICE = {
    "custom_cnn": "自定义 CNN (CustomCNN)",
    "vgg_face":   "VGG-Face",
    "resnet18":   "ResNet18 迁移学习",
}
MODEL_REGISTRY = list(MODEL_CHOICE.keys())

# ---------------------------------------------------------------------------
# 1. 自定义 CNN
# ---------------------------------------------------------------------------
class CustomCNN(nn.Module):
    """
    轻量 CNN：Conv-BN-ReLU-MaxPool 堆叠 + 自适应池化 + 全连接。
    专为 FER2013 48x48 灰度设计，参数量小（约几百万），单卡无压力。
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            # block1 48x48 -> 24x24
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d(2),
            # block2 24x24 -> 12x12
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2),
            # block3 12x12 -> 6x6
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# 2. VGG-Face（面向人脸表情的紧凑 VGG）
# ---------------------------------------------------------------------------
class VGGFace(nn.Module):
    """
    VGG-Face 风格网络：5 个卷积阶段的 VGG 骨架 + 全连接分类头。
    参数规模小于标准 VGG16，适合 FER2013。
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        cfg = [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]
        layers, in_ch = [], 1
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(2))
            else:
                layers += [nn.Conv2d(in_ch, v, 3, padding=1), nn.BatchNorm2d(v), nn.ReLU(True)]
                in_ch = v
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(2)
        self.classifier = nn.Sequential(
            nn.Linear(512 * 2 * 2, 1024), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(1024, 1024), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# 3. ResNet18 迁移学习
# ---------------------------------------------------------------------------
def build_resnet18(num_classes=NUM_CLASSES, pretrained=False):
    """
    构建 ResNet18。由于输入是 1 通道 48x48，若用预训练则用
    3 通道重复输入并启用 interpolation 以适配小尺寸；否则随机初始化。
    """
    weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
    model = tv_models.resnet18(weights=weights)
    if pretrained:
        # 在最后一个池化后加 AdaptiveAvgPool 以适配 48x48 输入
        model.avgpool = nn.AdaptiveAvgPool2d(1)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.bn1 = nn.BatchNorm2d(64)
    model.maxpool = nn.Identity()   # 取消首层大池化，保留更多细节
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ---------------------------------------------------------------------------
# 模型工厂
# ---------------------------------------------------------------------------
def build_model(name, num_classes=NUM_CLASSES, pretrained=False):
    name = name if isinstance(name, str) and name else "custom_cnn"
    name = name.lower()
    if name == "custom_cnn":
        return CustomCNN(num_classes)
    if name == "vgg_face":
        return VGGFace(num_classes)
    if name == "resnet18":
        return build_resnet18(num_classes, pretrained=pretrained)
    raise ValueError(f"未知模型: {name}，可选 {list(MODEL_CHOICE)}")


def param_count(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def model_summary_text(model):
    total, trainable = param_count(model)
    lines = [f"模型类型: {model.__class__.__name__}",
             f"参数量(总): {total:,}", f"可训练参数: {trainable:,}",
             f"输入: 1 × {IMG_SIZE} × {IMG_SIZE} (灰度)"]
    return "\n".join(lines)


def layer_iterator(model):
    """逐层遍历，返回 (深度, 名字, 模块) 列表。"""
    out = []

    def walk(module, prefix="", depth=0):
        for name, child in module.named_children():
            path = f"{prefix}.{name}" if prefix else name
            out.append((depth, path, child))
            walk(child, path, depth + 1)

    walk(model)
    return out


def format_shape_out(module, input_shape=(1, 1, IMG_SIZE, IMG_SIZE)):
    """前向得到每层输出 shape，用于结构可视化。"""
    tmp = model_like(module)
    device = "cpu"
    x = torch.zeros(input_shape)
    with torch.no_grad():
        try:
            tmp.eval()
            x = tmp(x)
        except Exception:
            return None
    if isinstance(x, (tuple, list)):
        x = x[0]
    return list(x.shape)


def model_like(module):
    """对当前模块构建等价模型（在临时模块上前向，避免共享状态）。"""
    import copy
    return copy.deepcopy(module)


def count_parameters(layer):
    return sum(p.numel() for p in layer.parameters())


# ---------------------------------------------------------------------------
# 断点 / 模型文件辅助
# ---------------------------------------------------------------------------
def list_checkpoints():
    """列出 checkpoints 目录下的 .pth/.pt 文件（断点文件优先，其余按名称排序）。"""
    if not os.path.isdir(CHECKPOINT_DIR):
        return []
    files = [f for f in os.listdir(CHECKPOINT_DIR)
             if f.lower().endswith((".pth", ".pt"))]
    # last_checkpoint.pth 放在最前，便于断点续训直接选中
    files.sort(key=lambda f: (0 if f.startswith("last_checkpoint") else 1, f))
    return files


def checkpoint_meta(path):
    """读取检查点的训练进度元数据（epoch, best_acc, 模型等）。"""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        return {"error": str(e)}
    meta = {"epoch": ckpt.get("epoch"),
            "best_acc": ckpt.get("best_acc"),
            "model": ckpt.get("model_name"),
            "optimizer": ckpt.get("optimizer_name")}
    return meta


def export_onnx(model, path, num_classes=NUM_CLASSES):
    """将 PyTorch 模型导出为 ONNX（使用稳定的 legacy 导出器，兼容任意 torch 版本）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.eval()
    dummy = torch.randn(1, 1, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(
        model, dummy, path,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=12,
        dynamo=False)   # 用 legacy TorchScript 导出器，避免新版 onnxscript 临时目录清理 bug
    return path
