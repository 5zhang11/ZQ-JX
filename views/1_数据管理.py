# -*- coding: utf-8 -*-
"""
页面 1：数据管理 —— 数据加载 / 数据显示 / 数据划分 / 数据增强
通过 render() 被 app.py 调用。
"""
import os
import sys
import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import (RAW_DIR, PROCESSED_DIR, AUGMENTED_DIR, FER2013_CSV,
                         EMOTION_MAP, NUM_CLASSES, DEFAULT_SPLIT)
from core.ui import render_page_header, render_env_banner
from core import data_utils as du


def render():
    render_page_header("📊", "数据管理",
                       "FER2013：约 35000 张 48×48 灰度人脸图，7 类表情",
                       right_side="加载 · 显示 · 划分 · 增强")
    render_env_banner()

    tab_load, tab_view, tab_split, tab_aug = st.tabs(
        ["① 数据加载", "② 数据显示", "③ 数据划分", "④ 数据增强"])

    # ------------------------------------------------------------------ 加载
    with tab_load:
        st.subheader("数据加载")
        st.markdown(
            f"将 Kaggle 下载的 `fer2013.csv` 放入目录：`{RAW_DIR}`\n\n"
            "数据格式（每行）：`emotion, pixels, Usage`（Usage 为可选列）。")

        csv_path = du.find_csv()

        col1, col2, col3 = st.columns(3)
        with col1:
            use_limit = st.checkbox("仅加载前 N 行（快速体验）", value=True)
        with col2:
            limit = st.number_input("N", min_value=100, max_value=40000,
                                    value=5000, step=500, disabled=not use_limit)
        with col3:
            st.write("")  # 占位

        if st.button("🚀 加载数据", type="primary", use_container_width=True):
            try:
                df = du.load_csv_data(limit=int(limit) if use_limit else None)
                st.session_state["df"] = df
                st.session_state["data_loaded"] = True
                st.success(f"加载成功！共 {len(df):,} 行，"
                           f"列：{list(df.columns)}")
            except FileNotFoundError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"加载失败：{e}")

        if st.session_state.get("df") is not None:
            st.info(f"当前已加载 **{len(st.session_state['df']):,}** 条样本（内存中）。")

        # ------------------------------------------------------ 一键获取
        with st.expander("📥 没有数据集？一键获取 FER2013"):
            st.markdown(
                "FER2013 约 **35,000** 张 48×48 灰度人像、7 类表情（Kaggle 官方）\n\n"
                "| 方式 | 说明 |\n"
                "|---|---|\n"
                "| ① 自动下载(kagglehub) | 需先 `pip install kagglehub`，且网络能直连 Kaggle |\n"
                "| ② 手动上传 | 用浏览器访问 Kaggle，下载 `fer2013.csv` 后拖到此页或放入 raw 目录 |\n")
            c1, c2 = st.columns(2)
            with c1:
                use_kh = st.checkbox("使用 kagglehub 自动下载", value=False)
            with c2:
                st.write("")
            if st.button("⬇️ 尝试获取数据集", type="primary", use_container_width=True):
                ok, msg = du.try_download_fer2013(use_kagglehub=use_kh)
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)

            st.markdown("---")
            files = st.file_uploader(
                "或直接上传 fer2013.csv（自动保存到 raw 目录）",
                type=["csv"], accept_multiple_files=False)
            if files is not None:
                import os as _os
                save_path = _os.path.join(RAW_DIR, "fer2013.csv")
                _os.makedirs(RAW_DIR, exist_ok=True)
                with open(save_path, "wb") as f:
                    f.write(files.getbuffer())
                ok, msg = du.inspect_csv(save_path)
                st.success("已保存: " + save_path)
                if ok:
                    st.success("✅ " + msg + "，点击上方「🚀 加载数据」即可使用。")
                else:
                    st.error("⚠️ " + msg + "，请上传正确的 FER2013 CSV。")

    # ------------------------------------------------------------------ 显示
    with tab_view:
        st.subheader("数据显示")
        df = st.session_state.get("df")
        if df is None:
            st.warning("请先在「数据加载」页加载数据。")
        else:
            st.dataframe(df.head(50), use_container_width=True)

            col_a, col_b = st.columns(2)
            with col_a:
                dist = du.distribution_df(df)
                st.write("**各类别分布：**")
                st.dataframe(dist, use_container_width=True)
            with col_b:
                fig = du.plot_distribution(df)
                st.pyplot(fig)

            c1, c2 = st.columns(2)
            with c1:
                st.write("**图像示例网格：**")
                fig2 = du.plot_sample_grid(df)
                st.pyplot(fig2)
            with c2:
                st.write("**每个表情各取 1 张：**")
                picks = du.one_per_emotion(df)
                import pandas as pd
                # 用 matplotlib 画 1 行 7 列
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig3, axes = plt.subplots(1, NUM_CLASSES, figsize=(12, 2.6))
                for i, (c, img) in enumerate(picks):
                    axes[i].imshow(img, cmap="gray")
                    axes[i].set_title(EMOTION_MAP[c], fontsize=9)
                    axes[i].axis("off")
                st.pyplot(fig3)

    # ------------------------------------------------------------------ 划分
    with tab_split:
        st.subheader("数据划分")
        df = st.session_state.get("df")
        if df is None:
            st.warning("请先在「数据加载」页加载数据。")
        else:
            has_usage = "Usage" in df.columns and df["Usage"].notna().any()
            if has_usage:
                st.info("检测到数据自带 Usage 列，将按官方划分 "
                        "(Training / PublicTest / PrivateTest) 划分。")
            st.markdown(
                "自定义比例划分：**训练集 : 验证集 : 测试集**（无 Usage 列时生效）")
            c1, c2, c3 = st.columns(3)
            with c1:
                tr_r = st.slider("训练集比例", 0.5, 0.9, 0.8, 0.05)
            with c2:
                va_r = st.slider("验证集比例", 0.05, 0.2, 0.1, 0.05)
            with c3:
                te_r = st.slider("测试集比例", 0.05, 0.2, 0.1, 0.05)
            ratios = {"train": tr_r, "val": va_r, "test": te_r}
            seed = st.number_input("随机种子", value=42, min_value=0)

            if st.button("✂️ 执行划分并保存", type="primary", use_container_width=True):
                train, val, test = du.split_dataset(df, ratios, int(seed))
                st.session_state["splits"] = {"train": train, "val": val, "test": test}
                info = du.save_split(dict(train=train, val=val, test=test),
                                     subdir=PROCESSED_DIR)
                st.success(du.split_summary(train, val, test))
                st.json(info)

            if st.session_state.get("splits") is not None:
                s = st.session_state["splits"]
                st.info("已划分：\n" + du.split_summary(s["train"], s["val"], s["test"]))

    # ------------------------------------------------------------------ 增强
    with tab_aug:
        st.subheader("数据增强")
        st.caption("对单张图实时预览增强效果；训练阶段另有在线增强自动应用。")
        techniques = st.multiselect(
            "选择增强方式（可多选）",
            ["flip_h", "flip_v", "rotate", "translate", "scale",
             "brightness", "contrast", "noise", "zoom"],
            default=["flip_h", "rotate", "brightness", "noise"])
        tech_names = {
            "flip_h": "水平翻转", "flip_v": "垂直翻转", "rotate": "旋转",
            "translate": "平移", "scale": "缩放", "brightness": "亮度",
            "contrast": "对比度", "noise": "噪声", "zoom": "放大",
        }
        if techniques:
            st.caption(" → ".join(tech_names[t] for t in techniques))
        factor = st.slider("每张生成增强张数", 1, 8, 4)
        if st.button("🎲 预览增强效果", use_container_width=True):
            fig = du.build_augmented_frame(techniques, int(factor))
            st.pyplot(fig)
            st.success(f"共展示 1 张原图 + {int(factor)} 张增强图")

        st.markdown("---")
        st.subheader("批量增强并固化到磁盘")
        df = st.session_state.get("df")
        if df is None:
            st.warning("需先加载数据才能批量增强。")
        else:
            st.caption("对当前加载的训练数据应用在线式增强并统计增强后规模。")
            if st.button("🔄 统计增强后规模", use_container_width=True):
                train = st.session_state.get("splits", {}).get("train")
                if train is None:
                    # 若未划分，直接用全部数据演示
                    train = df
                pixels, labels = du.apply_augmentation_to_split(
                    train, techniques, int(factor), seed=42)
                st.info(f"原训练样本 {len(train):,} → 增强后 {len(pixels):,} 样本")
                st.caption("（固化到磁盘的可复用 npz 在训练页在线增强即可，无需重复存储）")
