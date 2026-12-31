# CV-4 人脸表情识别系统 · 深度学习全栈训练平台

基于 **PyTorch + Streamlit** 的人脸表情七分类系统：数据加载 → 模型选择 → 训练（实时曲线）→ 模型管理 → 模型推理，全流程在一个网页里完成。

- 数据集：FER2013（35,887 张 48×48 灰度人脸图，7 类表情）
- 表情类别：生气、厌恶、恐惧、开心、悲伤、惊讶、中性
- 模型：自定义 CNN / VGG-Face 变体 / ResNet18
- 训练环境：本地 GPU 优先（CUDA），没有 GPU 自动回退 CPU

## 功能菜单

| 菜单 | 作用 |
|---|---|
| 1 数据管理 | 加载 FER2013、查看样本与类别分布、划分训练/验证/测试集、在线数据增强 |
| 2 模型库 | 选择模型、查看结构与参数量、可视化模型结构 |
| 3 模型训练 | 设置 batch / 学习率 / 优化器 / 轮数，支持断点续训，双图区实时对比训练与验证的 Loss 和准确率 |
| 4 模型管理 | 保存模型、格式转换（PyTorch → ONNX）、添加与删除模型文件 |
| 5 模型推理 | 加载新图片或摄像头，人脸检测后预测表情并给出七类概率 |

## 目录结构

```
app.py                  平台入口（Streamlit）
core/
  config.py             全局配置：路径、类别、超参数默认值
  data_utils.py         数据加载、划分、数据增强
  dataset.py            Dataset 定义
  models.py             三种模型定义与构建
  trainer.py            训练循环、断点续训、指标记录
  model_manage.py       模型保存 / 加载 / 格式转换 / 增删
  inference.py          PyTorch 与 ONNX 两种后端推理
  ui.py                 界面公共组件（曲线、卡片、样式）
views/
  1_数据管理.py … 5_模型推理.py    五个功能页面
.streamlit/config.toml  主题与运行配置
```

## 快速开始

1. 安装依赖（Python 3.10+，建议使用带 CUDA 的 PyTorch）：

```bash
pip install torch torchvision streamlit opencv-python numpy pandas pillow matplotlib onnx onnxruntime
```

2. 准备数据：把 Kaggle 下载的 `fer2013.csv` 放到 `data/raw/fer2013.csv`
   （下载地址：https://www.kaggle.com/datasets/deadskull7/fer2013 ）

3. 启动平台：

```bash
streamlit run app.py
```

浏览器会自动打开平台页面，按菜单 1 → 5 的顺序即可完成整个流程。

## 说明

- 首次加载数据会自动把 CSV 转成 npz 缓存到 `data/processed/`，之后加载只需秒级。
- 训练时最佳模型保存为 `checkpoints/best.pth`，定期检查点保存为 `checkpoints/last_checkpoint.pth`，可用于断点续训。
- 推理页会先用人脸检测裁剪出人脸，再送入模型；也可以直接对整张图预测。
- 模型文件（`.pth` / `.pt` / `.onnx`）体积较大，不随代码仓库提交，训练后可放入 `models/` 目录，或在模型管理页上传。
