# -*- coding: utf-8 -*-
"""
页面 4：模型管理 —— 训练完成模型的保存、格式转换(pt/pth/onnx)、增删模型文件
通过 render() 被 app.py 调用。
"""
import os
import sys
import torch
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import MODELS_DIR, CHECKPOINT_DIR, device_info
from core.ui import render_page_header, render_env_banner
from core import model_manage as mm
from core.inference import load_pytorch_model


def render():
    render_page_header("🗂️", "模型管理",
                       "训练完成模型的保存、格式转换(pt/pth/onnx)、增删模型文件",
                       right_side="pt · pth · onnx · ckpt")
    render_env_banner()

    tab_models, tab_convert, tab_add, tab_import = st.tabs(
        ["① 已保存模型", "② 格式转换", "③ 添加模型文件", "④ 保存/导入"])

    # ------------------------------------------------------------- 已保存模型
    with tab_models:
        st.subheader("models/ 目录模型文件")
        files = mm.list_saved_models()
        if not files:
            st.info("暂无可管理模型。去「模型训练」页训练，或在此页「添加模型文件」。")
        else:
            rows = []
            for f in files:
                p = os.path.join(MODELS_DIR, f)
                sz = os.path.getsize(p) / (1024 * 1024)
                rows.append({"模型文件": f, "大小(MB)": round(sz, 2),
                             "目录": "models/"})
            st.dataframe(rows, use_container_width=True)

            to_del = st.selectbox("选择要删除的模型", files)
            if st.button("🗑 删除该模型", use_container_width=True):
                try:
                    p = mm.delete_model(to_del)
                    st.success(f"已删除：{p}")
                    st.rerun()
                except Exception as e:
                    st.error(f"删除失败：{e}")

        st.divider()
        st.subheader("checkpoints/ 目录检查点")
        if os.path.isdir(CHECKPOINT_DIR):
            ck = [f for f in os.listdir(CHECKPOINT_DIR)
                  if f.lower().endswith((".pth", ".pt"))]
            if ck:
                st.caption("、".join(ck))
                mark = st.selectbox("从检查点另存为正式模型", ["（不使用）"] + ck)
                if mark != "（不使用）":
                    new_name = st.text_input("另存为模型名", value=mark.replace(".pth", ""))
                    if st.button("📥 另存为 models/ 中的可管理模型",
                                 use_container_width=True):
                        try:
                            src = os.path.join(CHECKPOINT_DIR, mark)
                            dst = mm.copy_model_into(src, new_name + ".pth")
                            st.success(f"已保存到：{dst}")
                            st.rerun()
                        except Exception as e:
                            st.error(f"保存失败：{e}")

    # ------------------------------------------------------------- 格式转换
    with tab_convert:
        st.subheader("格式转换 (.pth / .pt / .onnx)")
        sources = files or mm.list_saved_models()
        if not sources:
            st.warning("models/ 目录为空，先添加或训练一个模型。")
        else:
            src_f = st.selectbox("选择源模型", sources, key="cv_src")
            target_fmt = st.selectbox("转换为", ["onnx", "pth", "pt"])
            if st.button("🔄 执行转换", type="primary", use_container_width=True):
                try:
                    src = os.path.join(MODELS_DIR, src_f)
                    new_path, msg = mm.convert_format(src, target_fmt,
                                                      save_dir=MODELS_DIR)
                    st.success(f"{msg}：{new_path}")
                    st.rerun()
                except Exception as e:
                    st.error(f"转换失败：{e}")

    # ------------------------------------------------------------- 添加模型文件
    with tab_add:
        st.subheader("添加模型文件（导入到 models/）")
        st.markdown("支持 `.pth / .pt / .onnx / .ckpt` 文件，复制/移动到 `models/`。")
        up = st.file_uploader("上传模型文件", type=["pth", "pt", "onnx", "ckpt"])
        if up is not None:
            try:
                os.makedirs(MODELS_DIR, exist_ok=True)
                dst = os.path.join(MODELS_DIR, up.name)
                with open(dst, "wb") as f:
                    f.write(up.getbuffer())
                st.success(f"已上传到：{dst}")
                st.rerun()
            except Exception as e:
                st.error(f"上传失败：{e}")

        st.divider()
        st.subheader("从磁盘路径导入")
        pth = st.text_input("本地文件绝对路径", placeholder="例如 C:/models/my_model.pth")
        if pth and st.button("📂 导入", use_container_width=True):
            if os.path.isfile(pth):
                try:
                    dst = mm.copy_model_into(pth, base=MODELS_DIR)
                    st.success(f"已导入到：{dst}")
                    st.rerun()
                except Exception as e:
                    st.error(f"导入失败：{e}")
            else:
                st.error("路径不存在。")
