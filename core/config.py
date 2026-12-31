# -*- coding: utf-8 -*-
"""
全局配置模块：路径、常量、设备检测与默认超参数。
任何人脸表情识别全栈训练平台共享的配置中心。
"""
import os
import platform
import torch

# ---------------------------------------------------------------------------
# 项目根目录（本文件位于 <root>/core/config.py）
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# 目录路径
# ---------------------------------------------------------------------------
DATA_DIR        = os.path.join(ROOT_DIR, "data")
RAW_DIR         = os.path.join(DATA_DIR, "raw")          # FER2013 原始数据
PROCESSED_DIR   = os.path.join(DATA_DIR, "processed")     # 划分后的处理数据
AUGMENTED_DIR   = os.path.join(DATA_DIR, "augmented")     # 增强后的数据
MODELS_DIR      = os.path.join(ROOT_DIR, "models")        # 模型管理目录
CHECKPOINT_DIR  = os.path.join(ROOT_DIR, "checkpoints")   # 断点续训目录
RUNS_DIR        = os.path.join(ROOT_DIR, "runs")          # 训练运行记录
PREDICT_DIR     = os.path.join(ROOT_DIR, "predictions")   # 推理输出目录
LOG_DIR         = os.path.join(ROOT_DIR, "logs")          # 日志目录

# 确保目录存在
for _d in (DATA_DIR, RAW_DIR, PROCESSED_DIR, AUGMENTED_DIR,
           MODELS_DIR, CHECKPOINT_DIR, RUNS_DIR, PREDICT_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# FER2013 数据集配置
# ---------------------------------------------------------------------------
EMOTIONS = ["生气", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "中性"]
EMOTIONS_EN = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
EMOTION_MAP = {i: EMOTIONS[i] for i in range(7)}          # 0~6 -> 中文标签
NUM_CLASSES = 7
IMG_SIZE = 48                 # FER2013 分辨率 48x48
IMG_CHANNELS = 1              # 灰度图

DEFAULT_SPLIT = {"train": 0.8, "val": 0.1, "test": 0.1}   # 训练/验证/测试

# 常见 csv 文件名
FER2013_CSV = "fer2013.csv"

# ---------------------------------------------------------------------------
# 设备检测：优先 GPU，其次 CPU（自动回退）
# ---------------------------------------------------------------------------
def detect_device():
    """检测可用设备：CUDA GPU > MPS(Apple) > CPU。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def device_info():
    """返回人类可读的设备信息字符串，用于平台顶部展示。"""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)  # GB
        return (f"GPU: {name} | 显存 {total:.1f} GB | CUDA {torch.version.cuda}",
                torch.device("cuda"))
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "设备: Apple MPS (GPU)", torch.device("mps")
    # 读取 CPU 信息
    cpu = platform.processor() or os.cpu_count()
    return f"设备: CPU ({cpu}, {os.cpu_count()} 核)", torch.device("cpu")

# ---------------------------------------------------------------------------
# 默认训练超参数
# ---------------------------------------------------------------------------
DEFAULT_HPARAMS = {
    "batch_size": 64,          # 大作业要求 batch_size=64
    "learning_rate": 1e-3,
    "epochs": 50,
    "optimizer": "Adam",       # Adam / SGD / AdamW / RMSprop
    "momentum": 0.9,           # 仅 SGD 使用
    "weight_decay": 1e-4,
    "scheduler": "StepLR",
    "step_size": 10,
    "gamma": 0.1,
    "num_workers": 0,
    "seed": 42,
    "early_stop_patience": 10, # 早停耐心，0 表示关闭
    "resume": False,           # 是否断点续训
    "checkpoint_name": "",     # 续训的检查点文件名
    "model_name": "custom_cnn",  # custom_cnn / vgg_face / resnet18
}

# 可选优化器
OPTIMIZERS = ["Adam", "AdamW", "SGD", "RMSprop"]

# 断言
assert len(EMOTIONS) == NUM_CLASSES == len(EMOTIONS_EN) == 7
