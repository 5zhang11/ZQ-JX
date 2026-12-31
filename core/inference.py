# -*- coding: utf-8 -*-
"""
推理模块：加载训练好的模型，对单张图片 / 批量图片进行预测并可视化。
支持从 models/、checkpoints/ 加载 .pth/.pt/.onnx 权重。
"""
import os
import platform
import numpy as np
import cv2
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.config import (EMOTIONS, EMOTION_MAP, NUM_CLASSES, IMG_SIZE,
                         MODELS_DIR, CHECKPOINT_DIR, AUGMENTED_DIR)
from core.models import build_model

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def load_pytorch_model(model_path, model_name="custom_cnn", device=None):
    """
    加载 .pth/.pt 模型权重。
    - 若文件是完整 checkpoint（含 model_state），用其恢复；
    - 否则当作裸 state_dict（裸 .pth）。
    返回 (model, meta)。
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    meta = {}
    state = None
    if isinstance(ckpt, dict):
        if "model_state" in ckpt:
            meta = {k: ckpt.get(k) for k in ("epoch", "best_acc", "test_acc",
                                             "model_name", "optimizer_name", "cfg")}
            state = ckpt["model_state"]
            mn = ckpt.get("model_name") or meta.get("model_name")
            if mn:
                model_name = mn
        else:
            state = ckpt                                  # 裸 state_dict
    elif isinstance(ckpt, torch.Tensor):                  # 异常保护
        raise TypeError("无法识别的模型文件格式")
    else:
        state = ckpt

    model = build_model(model_name)
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return model, meta


def load_onnx_model(model_path):
    import onnxruntime as ort
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return sess


def visualize_predict(img_np_or_pil, model, label=None, device=None,
                      prob_bar=True, cmap="gray"):
    """对单张灰度图像预测并返回 (fig, pred_data)。"""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(img_np_or_pil, Image.Image):
        img = img_np_or_pil.convert("L")
        arr = np.array(img.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    else:
        arr = img_np_or_pil.astype(np.float32)
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        if arr.max() > 1.5:
            arr = arr / 255.0
        arr = cv2.resize(arr, (IMG_SIZE, IMG_SIZE))
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,48,48)
    pred, probs = predict_one(model, x)

    fig = plot_result(arr, pred, probs, label)
    return fig, pred, probs


def predict_one(model, x):
    """x: (1,1,48,48) tensor。返回 (pred_idx, probs[7])。

    兼容 ONNX Runtime 的 InferenceSession：session.run 返回的是 numpy 数组，
    不是可调用的 torch 模块。
    """
    if hasattr(model, "get_inputs") and hasattr(model, "run"):   # onnxruntime.InferenceSession
        arr = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
        out = model.run(None, {model.get_inputs()[0].name: arr})[0]
        logits = torch.from_numpy(np.asarray(out))
    else:
        with torch.no_grad():
            logits = model(x)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return int(torch.argmax(logits, dim=1)[0]), probs


def plot_result(arr, pred, probs, label=None):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    # 左：原始图像
    axes[0].imshow(arr, cmap="gray")
    axes[0].set_title(
        f"预测: {EMOTION_MAP[pred]}  (置信度 {probs[pred]*100:.1f}%)\n"
        + (f"真实: {EMOTION_MAP[label]}" if label is not None else "推理图片"))
    axes[0].axis("off")
    # 右：概率条形图
    axes[1].bar(EMOTIONS, probs, color=plt.cm.tab10(np.arange(NUM_CLASSES)))
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("各类别概率")
    axes[1].tick_params(axis="x", rotation=45)
    rng = np.random.RandomState(0)
    plt.tight_layout()
    return fig


def face_detect_for_inference(image, detector="haar"):
    """
    若要"加载新图片做人脸表情识别"，先用 OpenCV 人脸检测截取人脸区域再判别。
    返回 (face_crops:list, original_bgr)。若未检测到可用整图。
    """
    if isinstance(image, str):
        bgr = cv2.imread(image)
    else:
        bgr = image
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    crops = []
    for (x, y, w, h) in faces:
        crops.append(gray[y:y + h, x:x + w])
    if not crops:
        crops = [gray]
    return crops, bgr


def camera_stream():
    """返回摄像头捕捉器对象（用于实时 Demo 扩展）；失败返回 None。"""
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return None
        return cap
    except Exception:
        return None


def list_model_files():
    """列出 models/ 与 checkpoints/ 下所有模型文件。"""
    files = []
    for d in (MODELS_DIR, CHECKPOINT_DIR):
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".pth", ".pt", ".onnx", ".h5", ".ckpt")):
                    files.append((os.path.join(d, f), d, f))
    return files
