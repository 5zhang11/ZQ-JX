# -*- coding: utf-8 -*-
"""
浜鸿劯琛ㄦ儏璇嗗埆 (FER2013) 娣卞害瀛︿範鍏ㄦ爤璁粌骞冲彴
==========================================
鍏ュ彛锛歴treamlit run app.py

鑿滃崟缁撴瀯锛堜晶杈规爮锛夛細
  1. 鏁版嵁绠＄悊      鈥斺€?鏁版嵁鍔犺浇 / 鏁版嵁鏄剧ず / 鏁版嵁鍒掑垎 / 鏁版嵁澧炲己
  2. 妯″瀷搴?       鈥斺€?妯″瀷閫夋嫨 / 妯″瀷鍔犺浇 / 缁撴瀯鍙鍖?  3. 妯″瀷璁粌      鈥斺€?璁粌鍙傛暟 / 鏂偣缁 / 瀹炴椂 acc&loss 鍙屽浘瀵规瘮
  4. 妯″瀷绠＄悊      鈥斺€?妯″瀷淇濆瓨 / 鏍煎紡杞崲(pt/pth/onnx) / 澧炲垹妯″瀷
  5. 妯″瀷鎺ㄧ悊      鈥斺€?鍔犺浇鏂板浘鐗?/ 鎽勫儚澶?鐢ㄨ缁冨ソ鐨勬ā鍨嬮娴?"""
import os
import sys

# 淇濊瘉 import core
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

# 瀵煎叆 torch 涔嬪墠鍏堣缃?PyTorch CUDA 鍒嗛厤鍣紙涓嶇敓鏁堜篃涓嶄細鎶ラ敊锛?os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from core.config import device_info
from core.ui import render_page_header, render_env_banner, render_workflow, render_foot, inject_css

st.set_page_config(
    page_title="浜鸿劯琛ㄦ儏璇嗗埆璁粌骞冲彴",
    page_icon="馃槉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 渚ц竟鏍忕粺涓€鏍峰紡
SIDEBAR_CSS = """
<style>
    /* 渚ц竟鏍忔暣浣?*/
    section[data-testid="stSidebar"] > div {
        padding-top: 1.2rem;
        background: linear-gradient(180deg, #f9fbff 0%, #f0f4ff 100%);
    }

    /* 骞冲彴鏍囬 */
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

    /* 鐜淇℃伅寰界珷 */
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

    /* 鑿滃崟鍒嗗尯鏍囬 */
    .menu-section {
        font-size: 0.72rem;
        font-weight: 700;
        color: #adb5bd;
        letter-spacing: 0.14em;
        margin: 0.7rem 0.1rem 0.25rem 0.1rem;
        text-transform: uppercase;
    }

    /* 鑿滃崟閫夐」鍗＄墖 */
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

# 鑿滃崟瀹氫箟锛氬簭鍙?+ 鍥炬爣 + 鍚嶇О + 鎻忚堪
MENUS = [
    ("馃搳", "鏁版嵁绠＄悊", "鍔犺浇 / 鏄剧ず / 鍒掑垎 / 澧炲己", "views/1_鏁版嵁绠＄悊.py"),
    ("馃", "妯″瀷搴?, "閫夋嫨 / 鍔犺浇 / 缁撴瀯鍙鍖?, "views/2_妯″瀷搴?py"),
    ("馃幆", "妯″瀷璁粌", "鍙傛暟 / 鏂偣 / 瀹炴椂鏇茬嚎", "views/3_妯″瀷璁粌.py"),
    ("馃梻锔?, "妯″瀷绠＄悊", "淇濆瓨 / 杞崲 / 澧炲垹妯″瀷", "views/4_妯″瀷绠＄悊.py"),
    ("馃敭", "妯″瀷鎺ㄧ悊", "鏂板浘鐗?/ 鎽勫儚澶撮娴?, "views/5_妯″瀷鎺ㄧ悊.py"),
]
MENU_LABEL = {name: f"{icon}  {name}" for icon, name, _d, _p in MENUS}


def dev_info_str(dev: str) -> str:
    """鎶婅澶囦俊鎭帇缂╂垚寰界珷褰㈡€併€?""
    short = dev.split(",")[0].strip() if dev else "鏈煡"
    return short


def main():
    # 璁＄畻鐜
    dev, _ = device_info()
    gpu = "GPU" if "GPU" in dev or "CUDA" in dev else "CPU"

    # 渚ц竟鏍忓搧鐗屽尯
    st.sidebar.markdown('<div class="sidebar-brand">'
                        '<p class="brand-title">馃槉 琛ㄦ儏璇嗗埆骞冲彴</p>'
                        '<p class="brand-sub">FER2013 路 PyTorch 路 鍏ㄦ爤璁粌</p>'
                        '</div>', unsafe_allow_html=True)
    st.sidebar.markdown(SIDEBAR_CSS, unsafe_allow_html=True)

    # 鐜寰界珷
    st.sidebar.markdown(
        f'<div class="env-badge">鈿?<b>{gpu} 妯″紡</b><br/>{dev_info_str(dev)}</div>',
        unsafe_allow_html=True,
    )

    # 鍏ㄥ眬鐘舵€?    st.session_state.setdefault("data_loaded", False)
    st.session_state.setdefault("df", None)
    st.session_state.setdefault("splits", None)

    # 鑿滃崟閫夋嫨锛堟暟鎹啋妯″瀷鈫掕缁冣啋绠＄悊鈫掓帹鐞?鏄畬鏁存祦绋嬶級
    selected_idx = st.sidebar.radio(
        "**鍔熻兘鑿滃崟**", list(range(len(MENUS))),
        format_func=lambda i: f"{MENUS[i][0]}  {MENUS[i][1]}",
        label_visibility="collapsed",
    )

    # 娴佺▼姝ラ鎸囧紩
    st.sidebar.markdown('<div class="menu-section">鈻?澶勭悊娴佺▼</div>',
                        unsafe_allow_html=True)
    render_workflow([m[1] for m in MENUS], current_idx=selected_idx)

    # 褰撳墠妯″潡璇存槑
    st.sidebar.markdown('<div class="menu-section">鈻?褰撳墠妯″潡</div>',
                        unsafe_allow_html=True)
    st.sidebar.caption(MENUS[selected_idx][2])
    st.sidebar.markdown("---")
    st.sidebar.caption("浜斿ぇ妯″潡 路 浠庢暟鎹埌閮ㄧ讲")

    # 娓叉煋瀵瑰簲椤甸潰
    _run(MENUS[selected_idx][3])


def _run(path):
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    if not os.path.isfile(p):
        st.error(f"椤甸潰鏂囦欢缂哄け: {p}")
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location("dyn_page", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "render"):
        mod.render()


if __name__ == "__main__":
    main()
