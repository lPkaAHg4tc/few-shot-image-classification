# 少样本图像分类 (Few-Shot Image Classification)

上海大学 人工智能专业 机器学习课程期末项目。

## 任务

在仅有 5类 × 50张 = 250张 训练图（32×32 RGB 图像）的少样本设定下，
训练一个图像分类模型，对约 6.2 万张测试图进行分类。
评测指标采用 macro-F1 与 balanced accuracy。

> 注：数据集仅提供 Class_0 ~ Class_4 的匿名类别标签，未提供类别的具体语义含义。

## 方法概述

最终方案：DINOv2-base 视觉骨干 + LoRA 参数高效微调 + 无损翻转 TTA。

整体探索路径是：先用预训练模型做 zero-shot / Linear Probe 探底，
对比多个骨干（通用CLIP、BiomedCLIP、DINOv2）后锁定 DINOv2，
再用 LoRA 微调显著提升性能，最后用无损翻转 TTA 做收尾增强。
下表汇报分层5折交叉验证下的 macro-F1（balanced accuracy 趋势一致）。

| 阶段 | 方法 | 5折CV macro-F1 |
|------|------|----------------|
| Baseline | 通用CLIP (ViT-B/16) + Linear Probe | 0.44 |
| 实验 | BiomedCLIP + Linear Probe | 0.40 |
| 调优 | 通用CLIP + 调C值/预处理 | 0.47 |
| 换骨干 | DINOv2-base + Linear Probe | 0.48 |
| 主方案 | DINOv2 + LoRA 微调 | ~0.55（诚实评估） |
| 收尾 | + 无损翻转 TTA | +0.024 |

### 关键设计说明
- 严格遵守规则：仅使用单一骨干模型，不做多模型集成，不引入外部带标签数据。
- 诚实评估：采用分层5折交叉验证（Stratified 5-Fold CV）估计真实泛化性能，
  同时报告 macro-F1 与 balanced accuracy，
  避免"按验证集最佳epoch保存"带来的虚高分数。
- LoRA：仅微调 0.34%（约29万）参数，高效且抗过拟合。
- TTA：仅用无损翻转（水平/垂直/90°/270°旋转），避免插值失真。

## 仓库文件说明

本仓库包含以下文件（已上传）：

- `few_shot_image_classification.ipynb`：完整代码，覆盖数据加载、特征提取、
  多骨干对比实验、LoRA 训练、5折交叉验证评估、全量训练与 TTA 预测的全流程。
- `submission.csv`：在约 6.2 万张测试图上的最终预测结果，格式为 `filename,label`。
- `requirements.txt`：项目依赖列表。
- `README.md`：本说明文件。

以下文件未上传（不影响复现）：

- `final_lora_model.pth`：训练好的 LoRA 权重。该文件可通过运行 notebook
  自动重新生成，故未纳入仓库。
- 骨干模型权重（DINOv2-base，约 330MB）：体积较大，未上传；
  复现时从 ModelScope 自动下载（模型 ID：facebook/dinov2-base）。
- 数据集（`train_few_shot/` 与测试集）：来自课程仓库，受发布约定限制，
  未上传；复现时请自行从课程仓库 final-project/ 获取。

## 如何复现

1. 安装依赖：`pip install -r requirements.txt`
2. 下载骨干模型（从 ModelScope）：facebook/dinov2-base
3. 准备数据：课程仓库 final-project/train_few_shot/（5类，每类50张）
4. 运行 few_shot_image_classification.ipynb，按 cell 顺序执行：
   提取特征 → 多骨干对比 → LoRA 训练 → 全量训练最终模型 → TTA 预测生成 submission.csv。

## 环境

ModelScope 免费 Notebook (GPU: NVIDIA A10, 24GB) + Python 3.12 + CUDA。