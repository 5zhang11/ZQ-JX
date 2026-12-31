# -*- coding: utf-8 -*-
"""
训练模块：负责训练循环、验证/测试评估、早停、断点续训、指标记录与折线图绘制。
训练过程通过回调把每一步的 (train_acc, train_loss, val_acc, val_loss) 追加
到 history，供前端实时滚动显示并绘制两个图区对比。
"""
import os
import time
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from core.config import (CHECKPOINT_DIR, EMOTION_MAP, RUNS_DIR,
                         DEFAULT_HPARAMS, NUM_CLASSES)
from core.models import build_model
from core.dataset import build_loaders
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


class History:
    """训练指标历史容器，供前端实时访问。"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.epochs = []
        self.train_acc, self.train_loss = [], []
        self.val_acc, self.val_loss = [], []
        self.test_acc, self.test_loss = [], []

    def append(self, epoch, tr_acc, tr_loss, va_acc, va_loss,
               te_acc=None, te_loss=None):
        self.epochs.append(epoch)
        self.train_acc.append(tr_acc)
        self.train_loss.append(tr_loss)
        self.val_acc.append(va_acc)
        self.val_loss.append(va_loss)
        # 测试集曲线（每个 epoch 额外在 test_dl 上评估一次，曲线更密更实时）
        if te_acc is not None:
            self.test_acc.append(float(te_acc))
            self.test_loss.append(float(te_loss) if te_loss is not None else None)

    def to_dict(self):
        return {"epochs": self.epochs, "train_acc": self.train_acc,
                "train_loss": self.train_loss, "val_acc": self.val_acc,
                "val_loss": self.val_loss, "test_acc": self.test_acc,
                "test_loss": self.test_loss}

    def best(self):
        if not self.val_acc:
            return None
        i = int(np.argmax(self.val_acc))
        return {"epoch": self.epochs[i], "val_acc": self.val_acc[i],
                "val_loss": self.val_loss[i]}


def make_optimizer(model, cfg):
    """依据配置构建优化器与学习率调度器。"""
    name = cfg.get("optimizer", "Adam")
    lr = cfg.get("learning_rate", 1e-3)
    wd = cfg.get("weight_decay", 0.0)
    if name == "Adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif name == "AdamW":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif name == "SGD":
        opt = torch.optim.SGD(model.parameters(), lr=lr,
                              momentum=cfg.get("momentum", 0.9), weight_decay=wd)
    elif name == "RMSprop":
        opt = torch.optim.RMSprop(model.parameters(), lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    # 调度器
    sched = cfg.get("scheduler", "StepLR")
    if sched == "StepLR":
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg.get("step_size", 10),
                                              gamma=cfg.get("gamma", 0.1))
    elif sched == "CosineAnnealingLR":
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg.get("epochs", 50))
    elif sched == "ReduceLROnPlateau":
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", patience=cfg.get("step_size", 5), factor=cfg.get("gamma", 0.1))
    else:
        sch = torch.optim.lr_scheduler.StepLR(opt, 10, 0.1)
    return opt, sch


# ---------------------------------------------------------------------------
# 训练主循环（可被线程调用，前端读取 history 实时刷新）
# ---------------------------------------------------------------------------
class Trainer:
    def __init__(self, cfg, device=None):
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.history = History()
        self._stop = False                 # 前端停止信号
        self.running = False
        self.current_epoch = 0
        self.best_acc = 0.0
        self.start_time = None
        # 从加载结果填充
        self.loaded_epoch = 0

    def request_stop(self):
        self._stop = True

    # ---- 训练入口 ----
    def train(self, train_dl, val_dl, test_dl=None, progress_cb=None):
        cfg = self.cfg
        torch.manual_seed(int(cfg.get("seed", 42)))
        np.random.seed(int(cfg.get("seed", 42)))

        model = build_model(cfg.get("model_name", "custom_cnn"))
        model = model.to(self.device)
        optimizer, scheduler = make_optimizer(model, cfg)
        criterion = nn.CrossEntropyLoss()

        start_epoch = 0
        self.best_acc = 0.0
        self.history.reset()

        # 断点续训
        resume = cfg.get("resume", False)
        ckpt_path = cfg.get("resume_path") or cfg.get("checkpoint_name") or ""
        if resume and ckpt_path and os.path.isfile(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            self.best_acc = float(ckpt.get("best_acc", 0.0))
            if "history" in ckpt and isinstance(ckpt["history"], dict):
                h = ckpt["history"]
                self.history.epochs = list(h.get("epochs", []))
                self.history.train_acc = list(h.get("train_acc", []))
                self.history.train_loss = list(h.get("train_loss", []))
                self.history.val_acc = list(h.get("val_acc", []))
                self.history.val_loss = list(h.get("val_loss", []))
                self.history.test_acc = list(h.get("test_acc", []))
                self.history.test_loss = list(h.get("test_loss", []))
            note = f"从断点恢复，继续 epoch {start_epoch} (best_acc={self.best_acc:.3f})"
            if progress_cb: progress_cb("info", note)
            print(note)

        epochs_total = int(cfg.get("epochs", 50))
        patience = int(cfg.get("early_stop_patience", 0))
        no_improve = 0
        best_model = copy.deepcopy(model.state_dict())
        run_id = time.strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(RUNS_DIR, run_id)
        os.makedirs(run_dir, exist_ok=True)

        self.running = True
        self._stop = False
        self.start_time = time.time()

        for ep in range(start_epoch, epochs_total):
            if self._stop:
                if progress_cb: progress_cb("info", "训练已手动停止")
                break
            self.current_epoch = ep

            # ---- 训练一个 epoch ----
            model.train()
            tr_loss, tr_correct, tr_total = 0.0, 0, 0
            for images, labels in train_dl:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                tr_loss += loss.item() * images.size(0)
                _, pred = outputs.max(1)
                tr_correct += (pred == labels).sum().item()
                tr_total += labels.size(0)
                if self._stop:
                    if progress_cb: progress_cb("info", "训练已手动停止")
                    self.running = False
                    return self.best_model_state()
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                pass  # 用验证后再步进
            train_acc = tr_correct / max(tr_total, 1)
            train_loss = tr_loss / max(tr_total, 1)

            # ---- 验证 ----
            va_acc, va_loss = self.evaluate(model, val_dl, criterion)

            # ---- 测试集（每个 epoch 评估一次，供"训练/测试"两图区实时对比）----
            te_acc, te_loss = None, None
            if test_dl is not None:
                te_acc, te_loss = self.evaluate(model, test_dl, criterion)

            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(va_acc)
            else:
                scheduler.step()

            self.history.append(ep + 1, train_acc, train_loss, va_acc, va_loss,
                                te_acc, te_loss)

            # 早停与最优保存
            if va_acc > self.best_acc:
                self.best_acc = va_acc
                best_model = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            msg = (f"Epoch {ep+1}/{epochs_total}  train_loss={train_loss:.4f} "
                   f"train_acc={train_acc:.4f}  val_loss={va_loss:.4f} "
                   f"val_acc={va_acc:.4f}  best={self.best_acc:.4f}")
            if progress_cb: progress_cb("epoch", msg)
            print(msg)

            # 保存每 epoch 断点（断点续训 需要）
            ckpt_obj = {
                "epoch": ep, "best_acc": self.best_acc,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "model_name": cfg.get("model_name", "custom_cnn"),
                "optimizer_name": cfg.get("optimizer", "Adam"),
                "history": self.history.to_dict(),
                "cfg": cfg,
            }
            torch.save(ckpt_obj, os.path.join(CHECKPOINT_DIR, "last_checkpoint.pth"))
            torch.save(ckpt_obj, os.path.join(run_dir, "checkpoint_ep{}.pth".format(ep + 1)))

            if patience > 0 and no_improve >= patience:
                if progress_cb: progress_cb("info", f"早停触发 (连续 {patience} 轮未提升)")
                break

        # 训练结束
        self.running = False
        elapsed = time.time() - self.start_time

        # 加载最优参数并作最终测试评估
        model.load_state_dict(best_model)
        test_acc = test_loss = None
        if test_dl is not None:
            test_acc, test_loss = self.evaluate(model, test_dl, criterion)

        final_ckpt = {
            "epoch": self.current_epoch, "best_acc": self.best_acc,
            "model_state": best_model,
            "model_name": cfg.get("model_name", "custom_cnn"),
            "optimizer_name": cfg.get("optimizer", "Adam"),
            "history": self.history.to_dict(),
            "test_acc": test_acc, "test_loss": test_loss,
            "cfg": cfg, "elapsed": elapsed,
        }
        # 保存最终最佳模型到 models，便于模型管理
        self.save_final(final_ckpt, cfg.get("model_name", "custom_cnn"))

        summary = {"best_acc": self.best_acc, "test_acc": test_acc,
                   "test_loss": test_loss, "elapsed": elapsed,
                   "epochs_done": len(self.history.epochs)}
        if progress_cb: progress_cb("done", summary)
        print("训练完成:", summary)
        return cfg.get("model_name", "custom_cnn")

    def best_model_state(self):
        return self.best_acc

    # ---- 评估 ----
    def evaluate(self, model, dl, criterion=None):
        model.eval()
        criterion = criterion or nn.CrossEntropyLoss()
        loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in dl:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = model(images)
                loss += criterion(outputs, labels).item() * images.size(0)
                _, pred = outputs.max(1)
                correct += (pred == labels).sum().item()
                total += labels.size(0)
        if total == 0:
            return 0.0, 0.0
        return correct / total, loss / total

    # ---- 最终保存 ----
    def save_final(self, ckpt, model_name):
        from core.models import build_model
        safe_name = model_name if isinstance(model_name, str) else "model"
        path = os.path.join(CHECKPOINT_DIR, f"{safe_name}_best.pth")
        torch.save(ckpt, path)
        return path


# ---------------------------------------------------------------------------
# 结果绘图：两个图区（损失 & 准确率）各一条训练/验证曲线对比
# ---------------------------------------------------------------------------
def plot_training_history(history, save=None):
    """绘制训练/验证 的 loss 与 acc，两个图区横向对比。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ep = history.epochs
    # 测试集曲线（旧检查点可能没有，长度与 epochs 对齐）
    has_test = bool(getattr(history, "test_acc", None)) and \
        len(history.test_acc) == len(ep)
    te_ep = ep[:len(history.test_acc)] if has_test else []
    # 左侧：损失
    axes[0].plot(ep, history.train_loss, "o-", color="tab:blue", label="训练 Loss")
    axes[0].plot(ep, history.val_loss, "o-", color="tab:red", label="验证 Loss")
    if has_test:
        axes[0].plot(te_ep, history.test_loss, "s--", color="tab:green",
                     label="测试 Loss", alpha=0.85)
    axes[0].set_title("损失 (Loss)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    # 右侧：准确率
    axes[1].plot(ep, history.train_acc, "o-", color="tab:blue", label="训练 Acc")
    axes[1].plot(ep, history.val_acc, "o-", color="tab:red", label="验证 Acc")
    if has_test:
        axes[1].plot(te_ep, history.test_acc, "s--", color="tab:green",
                     label="测试 Acc", alpha=0.85)
    axes[1].set_title("准确率 (Accuracy)")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    fig.suptitle("训练过程实时对比", fontsize=13)
    plt.tight_layout()
    if save:
        os.makedirs(os.path.dirname(save), exist_ok=True)
        fig.savefig(save, dpi=120)
        plt.close(fig)
    return fig


def predict_batch(model, X, device=None):
    """对一批图像做预测，返回 (preds, probs)。X: (N,1,48,48) float tensor。"""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    X = X.to(device)
    with torch.no_grad():
        logits = model(X)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
    return preds.cpu().numpy(), probs.cpu().numpy()
