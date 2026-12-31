# -*- coding: utf-8 -*-
"""
数据模块：FER2013 数据加载、显示（分布统计/图像示意）、数据划分、数据增强。
"""
import os
import csv
import io
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.config import (RAW_DIR, PROCESSED_DIR, AUGMENTED_DIR, IMG_SIZE,
                         EMOTIONS, EMOTION_MAP, NUM_CLASSES, DEFAULT_SPLIT,
                         FER2013_CSV)

# 允许中文字体（避免 matplotlib 中文乱码）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# 1. 数据加载
# ---------------------------------------------------------------------------
def find_csv():
    """在 raw 目录下查找 fer2013.csv（支持大小写与常见变体）。"""
    if os.path.isfile(os.path.join(RAW_DIR, FER2013_CSV)):
        return os.path.join(RAW_DIR, FER2013_CSV)
    for f in os.listdir(RAW_DIR):
        if f.lower().endswith(".csv"):
            return os.path.join(RAW_DIR, f)
    return None


def load_csv_data(path=None, limit=None):
    """
    读取 FER2013 csv，返回 DataFrame。
    csv 格式：emotion, pixels, Usage(可选)
    pixels 为空格分隔的 2304 个 0~255 灰度像素。
    """
    path = path or find_csv()
    if path is None or not os.path.isfile(path):
        raise FileNotFoundError(
            f"未找到 FER2013 数据集 (fer2013.csv)，请放入: {RAW_DIR}。\n"
            "可到 Kaggle 下载：https://www.kaggle.com/datasets/msambare/fer2013")
    df = pd.read_csv(path)
    if limit and 0 < limit < len(df):
        df = df.sample(n=limit, random_state=42).reset_index(drop=True)
    return df


def _parse_pixels(s):
    """把像素字符串转成 48x48 numpy 灰度数组。"""
    arr = np.array(s.strip().split(), dtype=np.uint8)
    return arr.reshape(IMG_SIZE, IMG_SIZE)


def frames_from_df(df, limit=15):
    """从 DataFrame 抽取若干"标签+图像"对，用于前段/各表情示例展示。"""
    result = []
    for _, row in df.iterrows():
        label = int(row["emotion"])
        img = _parse_pixels(row["pixels"])
        result.append((label, img))
        if len(result) >= limit:
            break
    return result


def one_per_emotion(df, img_size=None):
    """每种表情抽取 1 张代表图，用于按类别展示。"""
    picks = []
    for c in range(NUM_CLASSES):
        sub = df[df["emotion"] == c]
        if len(sub) == 0:
            picks.append((c, np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)))
            continue
        img = _parse_pixels(sub.iloc[0]["pixels"])
        if img_size:
            img = np.array(Image.fromarray(img).resize((img_size, img_size)))
        picks.append((c, img))
    return picks


# ---------------------------------------------------------------------------
# 2. 数据显示
# ---------------------------------------------------------------------------
def distribution_df(df):
    """返回各类别样本数分布 DataFrame。"""
    counts = df["emotion"].value_counts().sort_index()
    dist = pd.DataFrame({
        "类别编码": counts.index,
        "表情": [EMOTION_MAP[int(i)] for i in counts.index],
        "样本数": counts.values,
    })
    dist["占比(%)"] = (dist["样本数"] / len(df) * 100).round(2)
    return dist


def plot_distribution(df, save=None, figsize=(9, 5)):
    """绘制表情分布柱状图。"""
    dist = df["emotion"].value_counts().sort_index()
    labels = [EMOTION_MAP[int(i)] for i in dist.index]
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(labels, dist.values, color=plt.cm.tab10(np.arange(NUM_CLASSES)))
    for i, v in enumerate(dist.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_title("FER2013 各类别样本分布")
    ax.set_xlabel("表情类别")
    ax.set_ylabel("样本数")
    plt.tight_layout()
    if save:
        os.makedirs(os.path.dirname(save), exist_ok=True)
        fig.savefig(save, dpi=120)
        plt.close(fig)
    return fig


def plot_sample_grid(df, cols=7, save=None):
    """绘制前若干图像的示意图网格。"""
    rows, count = 2, cols * 2
    picks = frames_from_df(df, limit=count)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.8))
    for idx in range(count):
        ax = axes[idx // cols][idx % cols]
        label, img = picks[idx]
        ax.imshow(img, cmap="gray")
        ax.set_title(EMOTION_MAP[int(label)], fontsize=9)
        ax.axis("off")
    fig.suptitle("FER2013 图像示例", fontsize=12)
    plt.tight_layout()
    if save:
        os.makedirs(os.path.dirname(save), exist_ok=True)
        fig.savefig(save, dpi=120)
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 3. 数据划分
# ---------------------------------------------------------------------------
def split_dataset(df, ratios=None, seed=42):
    """
    按比率划分为 train / val / test，返回三个 DataFrame。
    若 csv 自带 Usage 列，优先按 Usage 划分（train/PublicTest/PrivateTest）。
    """
    ratios = ratios or DEFAULT_SPLIT
    if "Usage" in df.columns:
        train = df[df["Usage"] == "Training"].reset_index(drop=True)
        val = df[df["Usage"] == "PublicTest"].reset_index(drop=True)
        test = df[df["Usage"] == "PrivateTest"].reset_index(drop=True)
        if len(train) == 0:
            train, val, test = _split_by_ratio(df, ratios, seed)
        return train, val, test
    return _split_by_ratio(df, ratios, seed)


def _split_by_ratio(df, ratios, seed):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(df))
    n_train = int(len(df) * ratios["train"])
    n_val = int(len(df) * ratios["val"])
    tr, va, te = idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]
    return (df.iloc[tr].reset_index(drop=True),
            df.iloc[va].reset_index(drop=True),
            df.iloc[te].reset_index(drop=True))


def save_split(splits, subdir=PROCESSED_DIR):
    """把划分结果保存为 numpy 数组文件，便于训练快速加载。"""
    os.makedirs(subdir, exist_ok=True)
    out = {}
    for name, df in splits.items():
        key = np.array([int(v) for v in df["emotion"]], dtype=np.int64)
        pixels = np.stack([_parse_pixels(p) for p in df["pixels"]])
        np.savez_compressed(os.path.join(subdir, f"{name}.npz"),
                            X=pixels.astype(np.float32) / 255.0, y=key)
        out[name] = (len(df), pixels.shape)
    return out


def load_split_npz(name, subdir=PROCESSED_DIR):
    """读取已保存的划分结果。"""
    path = os.path.join(subdir, f"{name}.npz")
    if not os.path.isfile(path):
        return None
    d = np.load(path)
    return d["X"], d["y"]


def split_summary(train, val, test):
    """返回划分情况的描述串。"""
    return (f"训练集: {len(train)} | 验证集: {len(val)} | 测试集: {len(test)} "
            f"(共 {len(train)+len(val)+len(test)})")


# ---------------------------------------------------------------------------
# 4. 数据增强
# ---------------------------------------------------------------------------
def augment_image(img, techniques, factor=1, seed=None):
    """
    对单张 48x48 灰度图应用增强。techniques 为字符串集：
    flip_h / flip_v / rotate / translate / scale / brightness / contrast / noise / zoom。
    返回增强后的图像列表（不含原图）。
    """
    from PIL import ImageOps
    rng = random.Random(seed)
    im = Image.fromarray(img)
    results = []
    for _ in range(factor):
        var = im.copy()
        if "flip_h" in techniques and rng.random() < 0.5:
            var = ImageOps.mirror(var)
        if "flip_v" in techniques and rng.random() < 0.5:
            var = ImageOps.flip(var)
        if "rotate" in techniques:
            ang = rng.uniform(-15, 15)
            var = var.rotate(ang, fillcolor=128, resample=Image.BILINEAR)
        if "translate" in techniques:
            dx, dy = rng.randint(-4, 4), rng.randint(-4, 4)
            var = var.transform(var.size, Image.AFFINE, (1, 0, dx, 0, 1, dy),
                                fillcolor=128)
        if "scale" in techniques:
            s = rng.uniform(0.85, 1.15)
            nw, nh = max(1, int(var.width * s)), max(1, int(var.height * s))
            var = var.resize((nw, nh)).resize(var.size)
        if "brightness" in techniques:
            b = rng.uniform(0.8, 1.2)
            var = ImageOps.autocontrast(Image.eval(var, lambda p: min(255, int(p * b))))
        if "contrast" in techniques:
            c = rng.uniform(0.8, 1.2)
            var = ImageOps.autocontrast(var)
            var = Image.eval(var, lambda p: min(255, max(0, int((p - 128) * c + 128))))
        if "noise" in techniques:
            arr = np.array(var).astype(np.float32)
            noise = rng.normal(0, 10, arr.shape)
            var = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
        if "zoom" in techniques:
            var = var.resize((60, 60)).crop((6, 6, 54, 54))
        results.append(np.array(var))
    return results


def _split_helper(df, ratios, seed):  # 兼容性助手（未使用）
    return _split_by_ratio(df, ratios, seed)


def build_augmented_frame(techniques, factor=1, seed=42):
    """生成一张"原图 + 增强效果"的对比图，用于平台展示增强效果。"""
    sample = np.random.RandomState(seed).randint(0, 255, (IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    variants = augment_image(sample, techniques, factor, seed)
    n = len(variants)
    fig, axes = plt.subplots(1, n + 1, figsize=(2.2 * (n + 1), 2.4))
    axes[0].imshow(sample, cmap="gray"); axes[0].set_title("原图"); axes[0].axis("off")
    for i, v in enumerate(variants):
        axes[i + 1].imshow(v, cmap="gray"); axes[i + 1].set_title(f"增强{i+1}"); axes[i + 1].axis("off")
    plt.tight_layout()
    return fig


def apply_augmentation_to_split(train_df, techniques, factor=1, seed=42):
    """
    对训练集执行在线式增强，返回扩展后的 (labels list, pixels list)。
    用于把增强固化到磁盘或统计增强规模。
    """
    new_pixels, new_labels = [], []
    for _, row in train_df.iterrows():
        img = _parse_pixels(row["pixels"])
        y = int(row["emotion"])
        for v in augment_image(img, techniques, factor, seed):
            new_pixels.append(v)
            new_labels.append(y)
    return new_pixels, new_labels


# ---------------------------------------------------------------------------
# 数据集下载辅助
# ---------------------------------------------------------------------------
# FER2013 的常见可下载来源（备用，避免单一源失效）。
FER2013_MIRRORS = [
    # kaggle 官方下载页（需要登录，仅作提示，无法直接下载）
    "https://www.kaggle.com/datasets/msambare/fer2013",
    # kagglehub 自动下载（有 kagglehub 包且网络可达时生效）
    "kagglehub:msambare/fer2013",
]

def sanitize_header(line):
    """把一行 csv 头规范化（兼容 'emotion,pixels,Usage' 的 BOM/空白）。"""
    return line.strip().lstrip("\ufeff")


def inspect_csv(path):
    """
    检查一个 csv 是否为合法 FER2013：
    返回 (ok, msg)，ok=True 表示首行含 emotion、pixels 且数据行像素个数一致。
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            head = sanitize_header(f.readline())
            first = f.readline()
        cols = [c.strip().lower() for c in head.split(",")]
        if "emotion" not in cols or "pixels" not in cols:
            return False, f"表头不含 emotion/pixels，实际: {head.strip()[:60]}"
        npx = len(first.split(",")[1].split())
        if npx != IMG_SIZE * IMG_SIZE:
            return False, f"像素维度异常: {npx} 个值（应为 {IMG_SIZE*IMG_SIZE}）"
        return True, f"合法 FER2013：首行数据 {npx} 像素/图，可直接训练"
    except Exception as e:
        return False, f"读取失败: {e}"


def try_download_fer2013(dest_dir=None, sources=None, use_kagglehub=False):
    """
    尝试下载 FER2013 到 dest_dir（默认 RAW_DIR）。
    返回 (ok, msg)。
    - 若已存在合法 fer2013.csv 则直接返回。
    - use_kagglehub=True 时尝试 kagglehub（自动从 Kaggle 拉取其缓存/直连）。
    - 其余镜像源若后续补充 URL 会在此尝试。

    说明：Kaggle 数据集需登录与网络直连，本函数优先复用本地文件与
    kagglehub 缓存；无法保证网络环境下一定成功。
    """
    dest_dir = dest_dir or RAW_DIR
    os.makedirs(dest_dir, exist_ok=True)
    target = os.path.join(dest_dir, FER2013_CSV)

    if os.path.isfile(target):
        ok, msg = inspect_csv(target)
        if ok:
            return True, f"已存在合法数据集: {target}\n{msg}"
        return False, f"存在文件但格式异常: {target}\n{msg}，请删除后重试。"

    if use_kagglehub:
        try:
            import kagglehub
            path = kagglehub.dataset_download("msambare/fer2013")
            candidates = []
            for root, _, files in os.walk(path):
                for fn in files:
                    if fn.lower().endswith(".csv"):
                        candidates.append(os.path.join(root, fn))
            if candidates:
                import shutil
                shutil.copy(candidates[0], target)
                ok, msg = inspect_csv(target)
                if ok:
                    return True, f"kagglehub 下载成功 -> {target}\n{msg}"
            return False, "kagglehub 已下载但仍未拿到合法 csv，请放 Kaggle 下载后手动放入。"
        except ImportError:
            return False, "未安装 kagglehub（pip install kagglehub），或网络无法访问 Kaggle。"
        except Exception as e:
            return False, f"kagglehub 下载失败: {e}"

    # sources 预留：后续若加入可匿名直连的镜像 URL 阵列，在此逐条尝试。
    if sources:
        import urllib.request
        for src in sources:
            try:
                print(f"[download] 尝试 {src}")
                urllib.request.urlretrieve(src, target)
            except Exception as e:
                print(f"[download] {src} 失败: {e}")
                continue
            if os.path.isfile(target):
                ok, msg = inspect_csv(target)
                if ok:
                    return True, f"下载成功 -> {target}\n{msg}"
        if os.path.isfile(target):
            os.remove(target)

    return (False,
            "无法自动获取数据集。请用浏览器访问 Kaggle：\n"
            "https://www.kaggle.com/datasets/msambare/fer2013\n"
            "下载 fer2013.csv 后放入: " + dest_dir)
