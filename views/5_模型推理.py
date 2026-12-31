# -*- coding: utf-8 -*-
"""
页面 5：模型推理 —— 加载训练好的模型，对新图片进行表情预测
通过 render() 被 app.py 调用。
"""
import os
import sys
import io
import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import (device_info, MODELS_DIR, CHECKPOINT_DIR, EMOTION_MAP)
from core.ui import render_page_header, render_env_banner
from core.inference import (list_model_files, load_pytorch_model, load_onnx_model,
                            visualize_predict, face_detect_for_inference)
from core.model_manage import list_saved_models

ONNX_SESSION = "onnx_session"
PT_SESSION = "pt_loaded"


def render():
    render_page_header("🔮", "模型推理",
                       "加载训练好的模型，对新图片进行7类表情预测",
                       right_side="图片 · 摄像头")
    render_env_banner()
    _, device = device_info()

    tab_image, tab_camera = st.tabs(["① 图片推理", "② 摄像头推理 (实时 Demo)"])

    # ------------------------------------------------------------- 图片推理
    with tab_image:
        st.subheader("选择已训练模型")
        files = list_model_files()
        if not files:
            st.warning("未找到模型文件。请先在「模型训练」页训练，或通过「模型管理」添加。")
        else:
            label_map = {os.path.join(d, f): f"{f}  ({os.path.basename(os.path.dirname(p))})"
                         for p, d, f in files}
            full = st.selectbox("模型文件", list(label_map.keys()),
                                format_func=lambda k: label_map[k])
            is_onnx = full.lower().endswith(".onnx")

            loaded = st.button("📥 加载模型", type="primary", use_container_width=True)
            if loaded:
                try:
                    if is_onnx:
                        sess = load_onnx_model(full)
                        st.session_state[ONNX_SESSION] = (sess, full)
                        st.session_state.pop(PT_SESSION, None)
                        st.success("ONNX 模型已加载 (CPU Runtime)。")
                    else:
                        model, meta = load_pytorch_model(full, device=device)
                        st.session_state[PT_SESSION] = (model, meta, full)
                        st.session_state.pop(ONNX_SESSION, None)
                        if meta:
                            st.success(f"PyTorch 模型已加载。元数据：{meta}")
                        else:
                            st.success("裸 state_dict 模型已加载。")
                except Exception as e:
                    st.error(f"加载失败：{e}")

            st.divider()
            st.subheader("选择要预测的图片")
            up = st.file_uploader("上传一张人脸图片（灰度或彩色均可）",
                                  type=["png", "jpg", "jpeg", "bmp", "gif"],
                                  key="inf_img")
            use_face_detect = st.checkbox(
                "启用 OpenCV 人脸检测（自动截取最大人脸再预测）", value=False)

            predict_clicked = st.button("🧪 开始预测", type="primary",
                                        use_container_width=True)
            result_slot = st.container()     # 预测结果常驻区（放在按钮下方）
            if predict_clicked:
                if up is None:
                    st.warning("请先上传一张图片。")
                elif not (st.session_state.get(PT_SESSION) or
                          st.session_state.get(ONNX_SESSION)):
                    st.warning("请先点击「加载模型」。")
                else:
                    # 结果存进 session_state，重跑后仍在下方常驻区渲染，不会点一下就被清空
                    st.session_state["pred_result"] = (up.getvalue(), use_face_detect)
            payload = st.session_state.get("pred_result")
            if payload is not None and (st.session_state.get(PT_SESSION) or
                                        st.session_state.get(ONNX_SESSION)):
                with result_slot:
                    _run_inference(io.BytesIO(payload[0]), payload[1], device)

    # ------------------------------------------------------------- 摄像头推理
    with tab_camera:
        st.subheader("摄像头实时表情识别（拓展 Demo）")
        st.caption("抓拍当前摄像头画面，做 人脸检测 + 表情分类（逐帧快照模式）。")
        if st.button("🎥 抓拍并识别"):
            try:
                import cv2
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    st.error("无法打开摄像头 (VideoCapture(0) 失败)。请检查权限/设备。")
                else:
                    ret, frame = cap.read()
                    cap.release()
                    if not ret:
                        st.error("未能抓取到画面。")
                    else:
                        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                 channels="RGB", use_container_width=True)
                        pt = st.session_state.get(PT_SESSION)
                        if pt is None:
                            st.warning("请先在「图片推理」页加载模型后，再用摄像头帧预测。")
                        else:
                            crops, _ = face_detect_for_inference(frame)
                            for i, crop in enumerate(crops):
                                fig, pred, probs = visualize_predict(
                                    crop, pt[0], device=device)
                                st.markdown(f"**人脸 {i + 1}：{EMOTION_MAP[pred]}** "
                                            f"(置信度 {probs[pred]*100:.1f}%)")
                                st.pyplot(fig, use_container_width=True)
            except Exception as e:
                st.error(f"摄像头不可用：{e}")


def _run_inference(up, use_face_detect, device):
    from PIL import Image
    import io
    img = Image.open(io.BytesIO(up.getbuffer())).convert("RGB")
    arr = np.array(img)
    print("inference image type", img.size, arr.shape)

    # 需要模型
    pt = st.session_state.get(PT_SESSION)
    onnx = st.session_state.get(ONNX_SESSION)

    if use_face_detect:
        # 转成 BGR 供 cv2 检测
        bgr = cv2_bgr(arr)
        try:
            crops, _ = face_detect_for_inference(bgr)
        except Exception as e:
            crops, _ = [cv2_gray(arr)], None
            st.caption(f"人脸检测回退到整图：{e}")
        st.write(f"检测到 **{len(crops)}** 个人脸区域。")
        for i, crop in enumerate(crops):
            if pt:
                fig, pred, probs = visualize_predict(crop, pt[0], device=device)
            else:
                _vis_onnx(onnx[0], crop)
                continue
            st.markdown(f"**人脸 {i + 1}： 预测 = {EMOTION_MAP[pred]}**")
            st.pyplot(fig, use_container_width=True)
    else:
        if pt:
            fig, pred, probs = visualize_predict(arr, pt[0], device=device)
            st.markdown(f"**预测结果： {EMOTION_MAP[pred]}** (置信度 {probs[pred]*100:.1f}%)")
            st.pyplot(fig, use_container_width=True)
        else:
            _vis_onnx(onnx[0], arr)


def cv2_bgr(arr):
    import cv2
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def cv2_gray(arr):
    import cv2
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def _vis_onnx(sess, img):
    import onnxruntime as ort
    import numpy as np
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from core.config import EMOTIONS, IMG_SIZE

    ar = np.array(Image.fromarray(np.asarray(img, dtype=np.uint8))
                  .convert("L").resize((IMG_SIZE, IMG_SIZE)),
                  dtype=np.float32) / 255.0
    x = ar[None, None, ...]
    onnx_pred = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    probs = np.exp(onnx_pred - onnx_pred.max(-1, keepdims=True))
    probs = probs / probs.sum(-1, keepdims=True)
    pred = int(probs.argmax(-1))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(ar, cmap="gray")
    axes[0].set_title(f"ONNX 预测: {EMOTION_MAP[pred]}")
    axes[0].axis("off")
    axes[1].bar(EMOTIONS, probs[0], color=plt.cm.tab10(np.arange(7)))
    axes[1].tick_params(axis="x", rotation=45)
    st.pyplot(fig, use_container_width=True)
