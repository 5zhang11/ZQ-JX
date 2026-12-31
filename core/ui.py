# -*- coding: utf-8 -*-
"""
统一 UI 组件：页头 / 环境横幅 / 指标卡 / 全局样式。
让五个页面顶部与信息展示保持一致，形成统一的视觉体系。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st

from core.config import device_info

# ---------------------------------------------------------------------------
# 全局样式（一次性注入）
# ---------------------------------------------------------------------------
GLOBAL_CSS = """
<style>
    /* ---- 主区背景与字体 ---- */
    .stApp {
        background: linear-gradient(180deg, #f6f7fb 0%, #eef1f8 100%);
        font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
    }
    /* 主区容器留白 */
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; }

    /* ---- 统一页头 ---- */
    .page-header {
        display: flex; align-items: center; gap: 1rem;
        padding: 1.1rem 1.3rem;
        background: linear-gradient(120deg, #ffffff 0%, #f7f5ff 100%);
        border: 1px solid #e9e3ff;
        border-radius: 16px;
        box-shadow: 0 2px 10px rgba(112,72,232,0.06);
        margin-bottom: 1.1rem;
    }
    .page-header .ph-icon {
        font-size: 2.1rem; flex: 0 0 auto;
        width: 3.2rem; height: 3.2rem;
        display: flex; align-items: center; justify-content: center;
        background: linear-gradient(135deg, #7048e8, #5f3dc4);
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(112,72,232,0.3);
    }
    .page-header .ph-title {
        font-size: 1.45rem; font-weight: 800; color: #2b2d42;
        margin: 0; letter-spacing: 0.02em;
    }
    .page-header .ph-sub {
        font-size: 0.82rem; color: #868e96; margin-top: 0.12rem;
    }
    .page-header .ph-right { margin-left: auto; text-align: right; }

    /* ---- 环境徽章 ---- */
    .env-banner {
        display: flex; align-items: center;
        gap: 0.6rem; flex-wrap: wrap;
        background: #ffffff; border: 1px solid #e9ecef;
        border-radius: 12px; padding: 0.55rem 0.9rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.03);
        font-size: 0.8rem; color: #495057;
    }
    .env-banner .badge {
        display: inline-flex; align-items: center; gap: 0.3rem;
        padding: 0.22rem 0.6rem; border-radius: 20px;
        font-weight: 600; font-size: 0.75rem;
    }
    .badge.gpu  { background: #e7f5ff; color: #1c7ed6; border: 1px solid #d0ebff; }
    .badge.cpu  { background: #fff3bf; color: #a9710a; border: 1px solid #ffe066; }
    .badge.ok   { background: #ebfbee; color: #2b8a3e; border: 1px solid #d3f9d8; }
    .badge.no   { background: #fff5f5; color: #c92a2a; border: 1px solid #ffe3e3; }
    .env-banner .sep { width: 1px; height: 14px; background: #dee2e6; }

    /* ---- 指标卡 ---- */
    .metric-row { display: flex; gap: 0.8rem; flex-wrap: wrap; margin: 0.2rem 0 0.9rem; }
    .metric-card {
        flex: 1 1 0; min-width: 150px;
        background: #ffffff; border: 1px solid #e9ecef;
        border-radius: 12px; padding: 0.7rem 0.9rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.03);
    }
    .metric-card .mc-label { font-size: 0.72rem; color: #868e96; letter-spacing: 0.03em; }
    .metric-card .mc-value { font-size: 1.35rem; font-weight: 800; color: #343a40; margin-top: 0.1rem; }
    .metric-card .mc-sub { font-size: 0.72rem; color: #adb5bd; margin-top: 0.08rem; }

    /* ---- 步骤指引条 ---- */
    .workflow {
        display: flex; align-items: center; gap: 0.25rem;
        background: #ffffff; border: 1px solid #e9ecef;
        border-radius: 12px; padding: 0.55rem 0.9rem;
        margin-bottom: 1.1rem; font-size: 0.78rem;
        overflow-x: auto; white-space: nowrap;
    }
    .workflow .step {
        display: inline-flex; align-items: center; gap: 0.35rem;
        padding: 0.28rem 0.7rem; border-radius: 20px;
        color: #868e96; flex: 0 0 auto;
    }
    .workflow .step.done  { background: #ebfbee; color: #2b8a3e; }
    .workflow .step.cur   { background: #7048e8; color: #ffffff; font-weight: 700;
                            box-shadow: 0 3px 8px rgba(112,72,232,0.35); }
    .workflow .step.todo  { background: #f1f3f5; color: #adb5bd; }
    .workflow .arrow { color: #ced4da; flex: 0 0 auto; }

    /* ---- 卡片式扩展容器 ---- */
    .ui-card {
        background: #ffffff; border: 1px solid #e9ecef;
        border-radius: 12px; padding: 0.85rem 1rem;
        margin: 0.4rem 0 0.9rem; box-shadow: 0 1px 4px rgba(0,0,0,0.03);
    }

    /* ---- 按钮统一 ---- */
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #7048e8, #5f3dc4);
        border: none; font-weight: 700;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #5f3dc4, #4c2bb3);
        box-shadow: 0 4px 12px rgba(112,72,232,0.35);
    }

    /* ---- 页脚 ---- */
    .ui-foot {
        margin-top: 2rem; padding-top: 0.8rem; border-top: 1px solid #e9ecef;
        text-align: center; color: #adb5bd; font-size: 0.75rem;
    }
</style>
"""


def inject_css(css: str = GLOBAL_CSS):
    """把全局样式注入页面（幂等）。"""
    if not st.session_state.get("_ui_css_injected"):
        st.markdown(css, unsafe_allow_html=True)
        st.session_state["_ui_css_injected"] = True


def render_page_header(icon: str, title: str, subtitle: str,
                       right_side: str = "", right_icon: str = "🧩"):
    """统一的页面顶部横幅。"""
    inject_css()
    right_html = (f'<div class="ph-right"><div style="font-size:0.7rem;'
                  f'color:#adb5bd;">{right_icon}</div><div style="font-size:0.85rem;'
                  f'font-weight:600;color:#495057;">{right_side}</div></div>'
                  if right_side else "")
    st.markdown(
        f'<div class="page-header">'
        f'<div class="ph-icon">{icon}</div>'
        f'<div><div class="ph-title">{title}</div>'
        f'<div class="ph-sub">{subtitle}</div></div>'
        f'{right_html}'
        f'</div>', unsafe_allow_html=True)


def render_env_banner():
    """环境 + 数据/模型就绪状态横幅（跨页统一）。"""
    inject_css()
    dev, device = device_info()
    gpu = "GPU" if ("GPU" in dev or "CUDA" in dev) else "CPU"
    gpu_cls = "gpu" if gpu == "GPU" else "cpu"
    gpu_txt = f"⚡ {gpu} 加速" if gpu == "GPU" else "🔅 CPU 模式"

    # 状态徽章
    from core.data_utils import load_split_npz
    from core.config import PROCESSED_DIR
    data_ready = load_split_npz("train", PROCESSED_DIR) is not None
    data_badge = ('<span class="badge ok">📦 数据已划分</span>' if data_ready
                  else '<span class="badge no">📦 数据未划分</span>')

    st.markdown(
        f'<div class="env-banner">'
        f'<span class="badge {gpu_cls}">{gpu_txt}</span>'
        f'<span class="sep"></span>'
        f'<span>{dev}</span>'
        f'<span class="sep"></span>'
        f'{data_badge}'
        f'</div>', unsafe_allow_html=True)
    return device


def metric_row(items):
    """items: list[(label, value, sub)] 渲染成指标卡片行。"""
    inject_css()
    cards = "".join(
        f'<div class="metric-card">'
        f'<div class="mc-label">{label}</div>'
        f'<div class="mc-value">{value}</div>'
        f'<div class="mc-sub">{sub}</div>'
        f'</div>' for label, value, sub in items)
    st.markdown(f'<div class="metric-row">{cards}</div>', unsafe_allow_html=True)


def step_badge(state: str, label: str) -> str:
    """把流程步骤渲染成徽章 html。state ∈ {done, cur, todo}。"""
    mark = {"done": "✓", "cur": "●", "todo": "○"}[state]
    return f'<span class="step {state}">{mark} {label}</span>'


def render_workflow(steps, current_idx: int):
    """steps: list[str]；current 高亮当前步骤，前面 done，后面 todo。"""
    inject_css()
    parts = []
    for i, label in enumerate(steps):
        state = "done" if i < current_idx else ("cur" if i == current_idx else "todo")
        parts.append(step_badge(state, label))
        if i < len(steps) - 1:
            parts.append('<span class="arrow">›</span>')
    st.markdown(f'<div class="workflow">{"".join(parts)}</div>',
                unsafe_allow_html=True)


def html_card(md_or_html: str, unsafe: bool = True):
    """把内容包成白色卡片。"""
    inject_css()
    st.markdown(f'<div class="ui-card">{md_or_html}</div>',
                unsafe_allow_html=unsafe)


def render_foot(text: str = "FER2013 · PyTorch · 全栈训练平台"):
    inject_css()
    st.markdown(f'<div class="ui-foot">😊 {text}</div>', unsafe_allow_html=True)
