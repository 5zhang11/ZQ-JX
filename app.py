# -*- coding: utf-8 -*-
"""
人脸表情识别 (FER2013) 深度学习全栈训练平台
==========================================
入口：streamlit run app.py

菜单结构（侧边栏）：
  1. 数据管理      —— 数据加载 / 数据显示 / 数据划分 / 数据增强
  2. 模型库        —— 模型选择 / 模型加载 / 结构可视化
  3. 模型训练      —— 训练参数 / 断点续训 / 实时 acc&loss 双图对比
  4. 模型管理      —— 模型保存 / 格式转换(pt/pth/onnx) / 增删模型
  5. 模型推理      —— 加载新图片 / 摄像头 用训练好的模型预测
"""
import os
import sys

# 保证 import core
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

# 导入 torch 之前先设置 PyTorch CUDA 分配器（不生效也不会报错）
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from core.config import device_info
from core.ui import render_page_header, render_env_banner, render_workflow, render_foot, inject_css

st.set_page_config(
    page_title="人脸表情识别训练平台",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 侧边栏统一样式
SIDEBAR_CSS = """
<style>
    /* 侧边栏整体 */
    section[data-testid="stSidebar"] > div {
        padding-top: 1.2rem;
        background: linear-gradient(180deg, #f9fbff 0%, #f0f4ff 100%);
    }

    /* 平台标题 */
    .sidebar-brand {
        text-align: center;
        padding: 0.4rem 0.2rem 0.2rem 0.2rem;
        margin-bottom: 0.2rem;
    }
    .sidebar-brand .brand-title {
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: 0.03em;
        background: linear-gradient(90deg, #3b5bdb, #6741d9);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .sidebar-brand .brand-sub {
        font-size: 0.75rem;
        color: #868e96;
        margin-top: 0.15rem;
        letter-spacing: 0.18em;
    }

    /* 环境信息徽章 */
    .env-badge {
        background: #e7f5ff;
        border: 1px solid #d0ebff;
        color: #1c7ed6;
        border-radius: 10px;
        padding: 0.55rem 0.7rem;
        font-size: 0.82rem;
        line-height: 1.5;
        margin: 0.2rem 0 0.6rem 0;
    }
    .env-badge b { color: #1864ab; }

    /* 菜单分区标题 */
    .menu-section {
        font-size: 0.72rem;
        font-weight: 700;
        color: #adb5bd;
        letter-spacing: 0.14em;
        margin: 0.7rem 0.1rem 0.25rem 0.1rem;
        text-transform: uppercase;
    }

    /* 菜单选项卡片 */
    .stRadio > div[role="radiogroup"] {
        gap: 0.25rem;
    }
    .stRadio label[data-baseweb="radio"] {
        padding: 0.55rem 0.7rem;
        border-radius: 10px;
        background: #ffffff;
        border: 1px solid #e9ecef;
        transition: all 0.15s ease;
    }
    .stRadio label[data-baseweb="radio"]:hover {
        border-color: #b197fc;
        background: #f3f0ff;
    }
    .stRadio label[data-baseweb="radio"] > div:first-child {
        align-items: center;
    }
    .stRadio label[data-baseweb="radio"]:has(input:checked) {
        background: linear-gradient(90deg, #7048e8, #5f3dc4);
        border-color: #5f3dc4;
        box-shadow: 0 4px 14px rgba(112, 72, 232, 0.35);
    }
    .stRadio label[data-baseweb="radio"]:has(input:checked) span {
        color: #ffffff !important;
        font-weight: 600;
    }
    .stRadio label[data-baseweb="radio"]:has(input:checked) div[data-testid="stMarkdownContainer"] {
        color: #ffffff;
    }
</style>
"""

# 菜单定义：序号 + 图标 + 名称 + 描述
MENUS = [
    ("📊", "数据管理", "加载 / 显示 / 划分 / 增强", "views/1_数据管理.py"),
    ("🧠", "模型库", "选择 / 加载 / 结构可视化", "views/2_模型库.py"),
    ("🎯", "模型训练", "参数 / 断点 / 实时曲线", "views/3_模型训练.py"),
    ("🗂️", "模型管理", "保存 / 转换 / 增删模型", "views/4_模型管理.py"),
    ("🔮", "模型推理", "新图片 / 摄像头预测", "views/5_模型推理.py"),
]
MENU_LABEL = {name: f"{icon}  {name}" for icon, name, _d, _p in MENUS}


def dev_info_str(dev: str) -> str:
    """把设备信息压缩成徽章形态。"""
    short = dev.split(",")[0].strip() if dev else "未知"
    return short


def main():
    # 计算环境
    dev, _ = device_info()
    gpu = "GPU" if "GPU" in dev or "CUDA" in dev else "CPU"

    # 侧边栏品牌区
    st.sidebar.markdown('<div class="sidebar-brand">'
                        '<p class="brand-title">😊 表情识别平台</p>'
                        '<p class="brand-sub">FER2013 · PyTorch · 全栈训练</p>'
                        '</div>', unsafe_allow_html=True)
    st.sidebar.markdown(SIDEBAR_CSS, unsafe_allow_html=True)

    # 环境徽章
    st.sidebar.markdown(
        f'<div class="env-badge">⚡ <b>{gpu} 模式</b><br/>{dev_info_str(dev)}</div>',
        unsafe_allow_html=True,
    )

    # 全局状态
    st.session_state.setdefault("data_loaded", False)
    st.session_state.setdefault("df", None)
    st.session_state.setdefault("splits", None)

    # 菜单选择（数据→模型→训练→管理→推理 是完整流程）
    selected_idx = st.sidebar.radio(
        "**功能菜单**", list(range(len(MENUS))),
        format_func=lambda i: f"{MENUS[i][0]}  {MENUS[i][1]}",
        label_visibility="collapsed",
    )

    # 流程步骤指引
    st.sidebar.markdown('<div class="menu-section">▸ 处理流程</div>',
                        unsafe_allow_html=True)
    render_workflow([m[1] for m in MENUS], current_idx=selected_idx)

    # 当前模块说明
    st.sidebar.markdown('<div class="menu-section">▸ 当前模块</div>',
                        unsafe_allow_html=True)
    st.sidebar.caption(MENUS[selected_idx][2])
    st.sidebar.markdown("---")
    st.sidebar.caption("五大模块 · 从数据到部署")

    # 渲染对应页面
    _run(MENUS[selected_idx][3])


def _run(path):
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    if not os.path.isfile(p):
        st.error(f"页面文件缺失: {p}")
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location("dyn_page", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "render"):
        mod.render()


if __name__ == "__main__":
    main()
