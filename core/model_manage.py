# -*- coding: utf-8 -*-
"""
模型管理模块：训练完成模型的保存、格式转换（.pth/.pt/.onnx）、
模型文件的新增与删除。
"""
import os
import shutil
import torch

from core.config import MODELS_DIR, CHECKPOINT_DIR, IMG_SIZE, NUM_CLASSES
from core.models import build_model


def list_saved_models():
    """列出 models/ 目录下所有模型文件（用户可管理的）。"""
    if not os.path.isdir(MODELS_DIR):
        return []
    return sorted([f for f in os.listdir(MODELS_DIR)
                   if f.lower().endswith(('.pth', '.pt', '.onnx', '.ckpt'))])


def get_model_path(filename, fallback_dirs=(MODELS_DIR, CHECKPOINT_DIR)):
    """在 models/ 与 checkpoints/ 中定位文件，返回完整路径。"""
    for d in fallback_dirs:
        p = os.path.join(d, filename)
        if os.path.isfile(p):
            return p
    for d in fallback_dirs:
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f == filename:
                    return os.path.join(d, f)
    return None


def delete_model(filename, base=MODELS_DIR):
    """删除模型文件。"""
    path = os.path.join(base, filename) if os.path.dirname(filename) == "" else filename
    if not os.path.isfile(path):
        path = get_model_path(filename)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"模型文件不存在: {filename}")
    os.remove(path)
    return path


def copy_model_into(src_path, new_name=None, base=MODELS_DIR):
    """把文件复制/导入到 models/ 目录（添加模型文件）。"""
    os.makedirs(base, exist_ok=True)
    if not new_name:
        new_name = os.path.basename(src_path)
    if not new_name.lower().endswith(('.pth', '.pt', '.onnx', '.ckpt')):
        new_name += '.pth'
    dst = os.path.join(base, new_name)
    if os.path.abspath(src_path) == os.path.abspath(dst):
        return dst
    shutil.copy2(src_path, dst)
    return dst


# ---------------------------------------------------------------------------
# 格式转换
# ---------------------------------------------------------------------------
def convert_format(src_path, target_fmt, model_name=None, save_dir=None):
    """
    格式转换：
      - target_fmt='pth'/'pt' : 彻底重新保存为裸 state_dict 或完整 checkpoint
      - target_fmt='onnx'    : 导出为 ONNX
    返回 (new_path, message)。
    """
    src = src_path
    save_dir = save_dir or MODELS_DIR
    os.makedirs(save_dir, exist_ok=True)
    ext = os.path.splitext(src)[1].lower()
    stem = os.path.splitext(os.path.basename(src))[0]

    if target_fmt in ("pth", "pt"):
        # 重新统一保存
        new_path = os.path.join(save_dir, f"{stem}.{target_fmt}")
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model_state" in ckpt:
            torch.save(ckpt, new_path)          # 已是完整 checkpoint
        else:
            # 包装成完整 checkpoint（便于二次加载）
            mn = model_name or "custom_cnn"
            torch.save({"model_name": mn, "model_state": ckpt}, new_path)
        return new_path, "已转换为 .{}".format(target_fmt)

    if target_fmt == "onnx":
        new_path = os.path.join(save_dir, f"{stem}.onnx")
        # 先加载模型再导出
        state = _load_state(src)
        mn = _guess_model(src)
        model = build_model(mn)
        model.load_state_dict(state, strict=False)
        model.eval()
        dummy = torch.randn(1, 1, IMG_SIZE, IMG_SIZE)
        torch.onnx.export(model, dummy, new_path,
                          input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=12, dynamo=False)
        return new_path, "已转换为 ONNX"

    raise ValueError(f"不支持的格式: {target_fmt}")


def _load_state(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        return ckpt["model_state"]
    return ckpt


def _guess_model(path):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            mn = ckpt.get("model_name")
            if mn:
                return mn
    except Exception:
        pass
    return "custom_cnn"
