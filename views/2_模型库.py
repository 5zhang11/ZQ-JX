# -*- coding: utf-8 -*-
"""
页面 2：模型库 —— 模型选择 / 模型加载 / 结构可视化
通过 render() 被 app.py 调用。
"""
import os
import sys
import torch
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import device_info, DEFAULT_HPARAMS
from core.ui import render_page_header, render_env_banner
from core import models as M


def render():
    render_page_header("🧠", "模型库",
                       "根据大作业要求选择要训练的模型，可加载并可视化模型结构",
                       right_side="Custom CNN · VGG-Face · ResNet18")
    render_env_banner()

    # ---------- 设备展示 ----------
    dev, device = device_info()
    del device
    st.markdown(f"**计算环境：** {dev}")

    # ---------- 模型选择 ----------
    st.subheader("模型选择")
    model_name = st.selectbox(
        "选择要训练的模型",
        options=list(M.MODEL_CHOICE.keys()),
        format_func=lambda k: M.MODEL_CHOICE[k],
        index=0,
        help="自定义CNN 轻量适合快速验证；VGG-Face 与 ResNet18 更复杂。")
    pretrained = False
    if model_name == "resnet18":
        pretrained = st.checkbox("使用预训练权重 (ImageNet)", value=False,
                                 help="48×48 灰度小图建议不预训练或关闭首层池化")

    st.session_state["selected_model"] = model_name

    # ---------- 构建设置 ----------
    st.markdown("---")
    st.subheader("模型构建与结构可视化")
    if st.button("🔧 构建并查看结构", type="primary", use_container_width=True):
        try:
            model = M.build_model(model_name, pretrained=pretrained)
            total, trainable = M.param_count(model)
            st.success(f"构建成功：{M.MODEL_CHOICE[model_name]}  |  "
                       f"参数量 {total:,} / 可训练 {trainable:,}")
            st.code(M.model_summary_text(model))
            with st.expander("📋 逐层结构明细", expanded=True):
                rows = []
                layers = M.layer_iterator(model)
                for depth, path, mod in layers:
                    cls = mod.__class__.__name__
                    params = M.count_parameters(mod)
                    rows.append({"层级": path, "类型": cls, "参数量": params})
                st.dataframe(rows, use_container_width=True)
            st.session_state["built_model"] = model
            st.session_state["built_model_name"] = model_name
        except Exception as e:
            st.error(f"模型构建失败：{e}")

    # ---------- 结构可视化（图形化流程） ----------
    model = st.session_state.get("built_model")
    if model is not None:
        st.markdown("### 图形式结构可视化")
        st.caption("以水平缩进列表展示输入 → 特征提取 → 分类流程。")
        vis_lines = _vis_flow(model, st.session_state.get("built_model_name"))
        st.code(vis_lines, language="text", line_numbers=False)


def _vis_flow(model, name):
    """把模型画成输入→特征→分类 的流程缩进图。"""
    lines = [f"输入: 1 × 48 × 48 (灰度)  ->  [模型: {name}]"]
    for depth, path, mod in M.layer_iterator(model):
        cls = mod.__class__.__name__
        p = M.count_parameters(mod)
        kw = ""
        if hasattr(mod, "out_channels") and not isinstance(mod, torch.nn.Sequential):
            kw += f" out={mod.out_channels}"
        elif hasattr(mod, "out_features"):
            kw += f" out={mod.out_features}"
        lines.append("   " * (depth + 1) + f"├─ {path}  ({cls}{kw}, {p:,} 参数)")
    lines.append("输出: 7 类表情概率（Softmax）")
    return "\n".join(lines)
