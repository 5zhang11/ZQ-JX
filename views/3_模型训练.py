# -*- coding: utf-8 -*-
"""
页面 3：模型训练 —— 训练参数 / 断点续训 / 实时 acc&loss 双图对比
通过 render() 被 app.py 调用。
"""
import os
import sys
import threading
import time
import numpy as np
import torch
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import (device_info, DEFAULT_HPARAMS, PROCESSED_DIR,
                         CHECKPOINT_DIR, OPTIMIZERS, NUM_CLASSES)
from core.data_utils import load_split_npz, split_summary
from core.dataset import build_loaders
from core.trainer import Trainer, plot_training_history
from core.models import list_checkpoints, checkpoint_meta, MODEL_CHOICE
from core.ui import render_page_header, render_env_banner

THREAD_KEY = "train_thread"


def render():
    render_page_header("🎯", "模型训练",
                       "训练参数 / 断点续训 / 实时 acc&loss 双图对比",
                       right_side="batch=64 · Adam · StepLR")
    render_env_banner()
    _, device = device_info()

    # 线程单例：确保同一时间只有一个训练线程
    existing = st.session_state.get(THREAD_KEY)
    if existing is not None and not existing.is_alive():
        st.session_state.pop(THREAD_KEY, None)

    trainer = st.session_state.get("trainer")

    tab_cfg, tab_run = st.tabs(["① 训练参数", "② 训练控制与可视化"])

    # ------------------------------------------------------------- 训练参数
    with tab_cfg:
        st.subheader("数据准备")
        # 检查已划分数据
        has_train = load_split_npz("train", PROCESSED_DIR) is not None
        if has_train:
            tr = load_split_npz("train", PROCESSED_DIR)
            va = load_split_npz("val", PROCESSED_DIR)
            te = load_split_npz("test", PROCESSED_DIR)
            # tr[0] 是 (N,48,48) 的 X，样本数 = X.shape[0]
            st.success(f"已就绪：训练 {tr[0].shape[0]:,} | 验证 {va[0].shape[0]:,} | 测试 {te[0].shape[0]:,}")
        else:
            st.warning("尚未划分数据。请到「📊 数据管理 → 数据划分」先执行划分并保存。")

        st.markdown("---")
        st.subheader("基础训练参数")

        model_name = st.selectbox(
            "模型", options=list(MODEL_CHOICE.keys()),
            format_func=lambda k: MODEL_CHOICE[k],
            index=_idx_of(st.session_state.get("selected_model"), list(MODEL_CHOICE.keys())))

        c1, c2, c3 = st.columns(3)
        with c1:
            batch_size = st.number_input("批次大小 (batch_size)", 1, 512,
                                         int(DEFAULT_HPARAMS["batch_size"]), 8)
        with c2:
            epochs = st.number_input("训练轮数 (epochs)", 1, 200,
                                     int(DEFAULT_HPARAMS["epochs"]), 1)
        with c3:
            lr = st.number_input("学习率 (learning_rate)", 1e-6, 1.0,
                                 float(DEFAULT_HPARAMS["learning_rate"]),
                                 1e-4, format="%.5f")

        c4, c5 = st.columns(2)
        with c4:
            optimizer = st.selectbox("优化器", OPTIMIZERS, index=OPTIMIZERS.index(
                DEFAULT_HPARAMS["optimizer"]))
        with c5:
            momentum = st.slider("动量 (SGD)", 0.0, 0.99, 0.9, 0.01)

        c6, c7, c8 = st.columns(3)
        with c6:
            wd = st.number_input("权重衰减 (weight_decay)", 0.0, 1e-2,
                                 float(DEFAULT_HPARAMS["weight_decay"]),
                                 1e-4, format="%.4f")
        with c7:
            scheduler = st.selectbox("学习率调度", ["StepLR", "CosineAnnealingLR",
                                                    "ReduceLROnPlateau"], index=0)
        with c8:
            step_size = st.number_input("StepLR 步长 / Plateau 耐心", 1, 100, 10, 1)

        c9, c10, c11 = st.columns(3)
        with c9:
            early_patience = st.number_input("早停耐心 (0=关闭)", 0, 100, 10, 1)
        with c10:
            augment = st.checkbox("训练时在线增强", value=True)
        with c11:
            seed = st.number_input("随机种子", 0, 9999, 42, 1)

        st.session_state["training_cfg"] = dict(
            model_name=model_name, batch_size=int(batch_size), epochs=int(epochs),
            learning_rate=float(lr), optimizer=optimizer, momentum=float(momentum),
            weight_decay=float(wd), scheduler=scheduler, step_size=int(step_size),
            early_stop_patience=int(early_patience), augment=bool(augment),
            seed=int(seed), num_workers=0,
        )

        st.markdown("---")
        st.subheader("断点续训")
        ckpts = list_checkpoints()
        if ckpts:
            chosen = st.selectbox("选择检查点续训（可选）", ["（不使用）"] + ckpts)
            resume = chosen != "（不使用）"
            if resume:
                cpath = os.path.join(CHECKPOINT_DIR, chosen)
                meta = checkpoint_meta(cpath)
                st.caption(f"该检查点元数据：{meta}")
        else:
            resume = False
            st.caption("暂无可用检查点（checkpoints/ 目录为空）。")

        st.session_state["training_cfg"]["resume"] = resume
        if resume:
            st.session_state["training_cfg"]["resume_path"] = (
                os.path.join(CHECKPOINT_DIR, chosen))

        if resume:
            st.warning("断点续训将忽略上方 batch_size/学习率/调度器设置，直接沿用检查点中的训练状态。")

    # ------------------------------------------------------------- 训练控制
    with tab_run:
        st.subheader("训练控制")
        cfg = st.session_state.get("training_cfg")
        running = trainer is not None and trainer.running

        if not running:
            if st.button("▶️ 开始训练", type="primary", use_container_width=True,
                         disabled=cfg is None):
                if cfg is None:
                    st.error("请先在「训练参数」页设置参数。")
                else:
                    _start_train(cfg, device)
        else:
            if st.button("⏹ 停止训练", use_container_width=True):
                trainer.request_stop()
                st.info("已请求停止，等待当前批次结束……")

        # 训练线程运行中自动刷新页面，实时曲线 / 指标持续更新
        # 注意：必须放在 st.button 之后，否则 st.rerun() 会中断本次脚本，
        # 按钮点击事件（开始训练）会被丢弃，导致训练线程根本不会启动。
        if running:
            time.sleep(1.0)
            st.rerun()

        st.markdown("---")
        st.subheader("训练实时进度（两图区对比）")

        if trainer is not None:
            h = trainer.history
            info_c = st.columns(3)
            info_c[0].metric("当前 Epoch", trainer.current_epoch + 1 if trainer.running
                             else (h.epochs[-1] if h.epochs else 0))
            info_c[1].metric("最佳验证准确率", f"{trainer.best_acc:.4f}")
            info_c[2].metric("训练状态", "训练中" if trainer.running else "已结束/空闲")

            if len(h.epochs) > 0:
                fig = plot_training_history(h)
                st.pyplot(fig, use_container_width=True)
                # 最新一行指标表格
                last = h.epochs[-1]
                i = h.epochs.index(last)
                rows = {"Train Loss": f"{h.train_loss[i]:.4f}",
                        "Val Loss": f"{h.val_loss[i]:.4f}",
                        "Train Acc": f"{h.train_acc[i]:.4f}",
                        "Val Acc": f"{h.val_acc[i]:.4f}"}
                if i < len(getattr(h, "test_acc", [])) and h.test_acc[i] is not None:
                    rows["Test Loss"] = f"{h.test_loss[i]:.4f}"
                    rows["Test Acc"] = f"{h.test_acc[i]:.4f}"
                st.caption(f"最新 Epoch {last}： " + " | ".join(
                    f"{k}={v}" for k, v in rows.items()))
        else:
            st.info("尚未开始训练。设置好参数后点击「开始训练」。（训练中刷新页面或切换菜单后，点「开始训练」会从最近检查点续训）")


def _idx_of(val, lst):
    try:
        return lst.index(val)
    except ValueError:
        return 0


# ---------------------------------------------------------------------------
# 后台训练线程
# ---------------------------------------------------------------------------
def _start_train(cfg, device):
    # 读取划分数据
    tr = load_split_npz("train", PROCESSED_DIR)
    va = load_split_npz("val", PROCESSED_DIR)
    te = load_split_npz("test", PROCESSED_DIR)
    if tr is None or va is None:
        raise RuntimeError("缺少划分数据，请先在数据页执行数据划分。")

    train_dl, val_dl, test_dl = build_loaders(
        tr, va, te, batch_size=cfg["batch_size"], num_workers=0,
        augment=cfg["augment"], seed=cfg["seed"])

    trainer = Trainer(cfg, device=device)
    st.session_state["trainer"] = trainer

    def progress_cb(kind, payload):
        pass  # history 内部已记录，前端轮询读取

    thread = threading.Thread(target=_train_worker,
                              args=(trainer, train_dl, val_dl, test_dl, cfg),
                              daemon=True)
    thread.start()
    st.session_state[THREAD_KEY] = thread
    st.success("训练已在后台启动。请在本页稍候，实时曲线会自动刷新。")


def _train_worker(trainer, train_dl, val_dl, test_dl, cfg):
    try:
        trainer.train(train_dl, val_dl, test_dl, progress_cb=None)
    except Exception as e:
        import traceback
        print("训练出错:", e)
        traceback.print_exc()
        trainer.running = False
        # 记录错误以便前端展示
        trainer.last_error = str(e)
