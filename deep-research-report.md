# 人体姿态识别系统设计与实现深度分析报告

## 执行摘要

本报告从工程落地角度，给出一个可在"通用笔记本或小型GPU服务器"上运行的**人体姿态识别系统最小可行Demo（MVP）**设计与实现方案：以单阶段**YOLO系姿态模型（检测+关键点回归）**为核心，结合**多人跟踪**与**基于关键点序列的动作分类**，实现**≥15 FPS**的实时推理与**≥8类常见运动状态识别**，并提供**统计分析、可视化交互与报告导出**能力。关键工程路径是：用现成可训练可导出的姿态模型快速打通全流程，在数据与动作类别逐步明确后，通过迁移学习与增广策略快速逼近目标精度与实时性。系统在推理侧优先采用**ONNX/TensorRT/OpenVINO**等加速路线，并通过异步流水线、队列解耦与批内/批间优化实现稳定低延迟。

---

## 需求范围与关键假设

### 明确假设（未指定部分按题目要求补全）

- **目标运行平台**：通用笔记本（可选独显）或小型GPU服务器
- **实时帧率目标**：≥15 FPS
- **输入**：USB摄像头/笔记本摄像头/RTSP
- **多人场景**：默认支持（至少可同时跟踪2–5人）
- **动作类别**：由我方定义为常见运动：跑步、跳跃、深蹲、弓步、俯卧撑、仰卧起坐、挥臂、站立/行走（可合并或拆分为8类以上）

### MVP功能需求与验收口径（必须项逐条映射）

- **基于YOLO的姿态检测与关键点回归**：单阶段输出人体框+关键点；默认采用COCO-17关键点（x,y,vis/score），支持导出多格式推理；可在本地摄像头实时跑通。

- **数据增强与迁移学习策略**：支持常见几何/颜色增广（mosaic、mixup、随机透视/仿射、HSV抖动等）与冻结层微调；可接入Albumentations做高级增广。

- **实时识别≥8类运动状态**：基于关键点时序（滑窗）输出动作标签与置信度；动作分类可从"规则基线"升级到"轻量时序模型（TCN/GRU/ST-GCN/PoseC3D）"。骨架动作识别可参考ST-GCN与PoseC3D等路线。

- **运动状态统计与可视化**：按人ID统计各动作累计时长、次数/重复次数、占比；提供时间轴/柱状/堆叠面积等图表；实时叠加骨架与标签。

- **导出报告**：导出CSV/JSON（原始事件与统计）、HTML（交互图表）、PDF（静态报告，可由HTML转PDF）；Plotly支持导出HTML与静态图片/PDF。

---

## 技术选型对比与推荐

本节给出"候选→推荐"的工程选型，并解释为何这些组合最适合MVP快速落地与后续扩展。

### 技术选型对比表

| 子系统 | 候选方案 | 推荐方案（MVP） | 关键理由 |
|--------|----------|-----------------|----------|
| 训练框架 | PyTorch / TensorFlow | PyTorch生态优先 | 动作识别与OpenMMLab生态（MMPose/MMAction2）以PyTorch为主；Ultralytics训练/导出链路成熟、上手快。 |
| YOLO版本/实现 | Ultralytics YOLO（含YOLOv8/YOLO11/YOLO26等系列）、YOLOv7系实现、其他衍生（YOLO-Pose等论文实现） | Ultralytics YOLO Pose（优先选小模型，如n/s） | 官方文档支持Pose任务训练/验证/导出，并给出COCO-Pose基准速度与精度；支持ONNX/TensorRT/OpenVINO等一键导出。 |
| 关键点回归方法 | Heatmap-based（HRNet等）、Heatmap-free/Regression-based（YOLO-Pose/Ultralytics pose head等） | Heatmap-free（YOLO Pose head 输出关键点） | 在MVP实时性目标下，单阶段"检测+关键点"更利于端到端与部署；热力图法精度强但算力/后处理开销更高，适合后续精度升级。YOLO-Pose论文也强调heatmap-free并与OKS目标关联。 |
| 推理加速 | ONNX Runtime（CUDA/TensorRT EP）、TensorRT engine、OpenVINO、Triton Server | 小型GPU：TensorRT；CPU-only：OpenVINO或ONNX Runtime；服务化：Triton（可选） | TensorRT是NVIDIA推理优化SDK，支持混合精度与低延迟；ONNX Runtime通过CUDA/TensorRT EP硬件加速；OpenVINO提供面向CPU/GPU/NPU的推理优化与吞吐/延迟提示；Triton支持模型仓库与调度/批处理。 |
| 多人跟踪 | ByteTrack、DeepSORT等；或Ultralytics自带Track模式 | ByteTrack（或直接用Ultralytics Track模式封装） | ByteTrack属于tracking-by-detection范式，强调"关联低分框"缓解遮挡导致的ID断裂，并公开报告在MOT基准上高效运行；适合与YOLO检测输出结合。 |
| 后端服务 | FastAPI + WebSocket / gRPC | FastAPI + WebSocket（MVP） | FastAPI提供WebSocket示例与测试方式，便于实时推流与前后端解耦；后续可加鉴权与多路订阅。 |
| 前端可视化 | Apache ECharts / Plotly / Grafana等 | ECharts（Web）或Plotly（Python端原型） | ECharts提供多种图表类型与Canvas/SVG渲染，适合实时仪表盘；Plotly便于Python生成交互HTML与导出静态图，用于MVP报告导出链路。 |
| 快速UI原型 | Streamlit、Gradio、React等 | Streamlit（原型）→ Web前端（增强版） | Streamlit可快速做端到端演示；Ultralytics也提供与Streamlit结合的实时推理指南；实时媒体可用streamlit-webrtc增强。 |
| 标注工具 | CVAT、Label Studio等 | CVAT（COCO Keypoints导出） | CVAT文档覆盖COCO Keypoints格式，便于与COCO生态指标与格式转换对齐；也便于后续统一数据管理。 |
| 数据增强库 | Albumentations、torchvision等 | Albumentations（可选增强） | Albumentations可与Ultralytics训练管线集成，扩展模糊、CLAHE、灰度化等增广且有测试支撑。 |

---

## 数据集与标注方案

### 姿态模型数据集推荐与扩充思路

#### 公开数据集优先级（面向人体2D关键点）

- **COCO Keypoints/COCO-Pose**：MVP默认"以COCO-17关键点为骨架协议"，并使用预训练Pose权重进行迁移学习；Ultralytics给出COCO-Pose数据结构、关键点维度kpt_shape与预训练模型速度/精度指标。

- **MPII Human Pose**：覆盖大量日常活动并带活动标签；官方页面给出规模（约25K图像、40K人、410活动）与用途，有利于做跨域预训练或补充长尾姿态。

- **CrowdPose**：专注拥挤遮挡场景，有助于提升多人/遮挡鲁棒性。

- **PoseTrack**：视频多人姿态与跟踪标注，适合训练/验证"视频一致性+多人ID稳定"的系统级能力。

#### 工程建议（扩充与域适配）

在目标场景（健身房/宿舍/户外）采集少量视频帧，采用"**先用预训练YOLO Pose自动打点→人工校正**"的半自动流程，快速形成域内数据；同时引入不同光照、服饰、摄像头高度与角度，覆盖MVP最常见的分布偏移（domain shift）。Ultralytics提供COCO→YOLO格式（含关键点）转换工具，便于统一训练格式。

### 动作识别数据集与标注策略

动作识别在MVP中建议采用"两段式数据构建"：

1. 用姿态模型对视频抽取关键点序列（每帧17×(x,y,score/vis)），按人ID（跟踪后）形成轨迹；
2. 对轨迹片段打动作标签（弱标注：起止时间+动作类），生成训练样本（滑窗切片）。

**可选公开数据集用于预训练/对比：**

- **NTU RGB+D**：大规模RGB+D动作数据集，包含骨架数据，常用于骨架动作识别基准；论文给出规模与采集方式。

- **Penn Action**：提供视频序列与人体关节标注（15类动作，2326序列），可用于"2D关键点+动作标签"的预训练或基线验证。

> **现实约束**：公开动作数据的标签集合与"深蹲/俯卧撑/弓步"等健身动作常不完全匹配，因此MVP通常仍需要少量自采自标数据来对齐目标动作定义。

### 标注格式与工具链

- **标注工具**：CVAT导出COCO Keypoints格式；其文档对COCO Keypoints格式用途与结构有说明。

- **训练格式**：Ultralytics支持"YOLO Pose文本格式+dataset YAML"，并支持COCO格式标签转换到YOLO格式（use_keypoints=True）。

- **关键点元信息**：如果采用OpenMMLab路线，MMPose强调数据集元信息（关键点定义、对称关系、权重、sigma等）对训练/评测的重要性。

---

## 模型架构与训练实现细节

### MVP整体模型分层

MVP建议采用**"姿态检测（YOLO Pose）+ 动作分类器（关键点时序）"**的解耦架构，便于独立迭代：

- **姿态检测**：单模型输出人体检测框与关键点；默认17关键点映射，且支持导出ONNX/TensorRT等格式。

- **动作分类**：输入滑窗关键点序列，输出8类（或更多）动作标签；可从轻量MLP/TCN过渡到ST-GCN或PoseC3D等成熟骨架动作识别网络。

### 网络结构示意图（文字版）

```text
[视频帧 RGB]
   -> YOLO Pose (Backbone + Neck + Pose Head)
        -> {bbox, conf, keypoints[17,3]}
   -> Tracker (按bbox关联，得到person_id)
   -> Keypoints Buffer (按person_id维护滑窗T帧)
   -> Action Classifier (TCN/GRU/ST-GCN/PoseC3D)
        -> {action_label, action_prob}
```

其中，Ultralytics的Pose推理后处理会从预测张量的"extra字段"中提取关键点并按kpt_shape重排，说明其输出在工程上可稳定解析与复用。

### 损失函数与训练超参（姿态模型）

Ultralytics在配置中显式暴露了姿态训练损失权重，如pose（关键点定位损失权重）、kobj（关键点objectness损失权重）、rle（RLE残差对数似然损失权重），便于迁移学习时做loss re-weight以适配自定义关键点可见性与噪声分布。

从其loss参考文档可见：关键点损失由"关键点回归误差"与"关键点存在性二分类（objectness）"等组成，并提供RLE相关方法；这对遮挡/可见性不稳定的数据尤其重要（可用kobj权重或可见性处理策略做工程调参）。

#### 建议的姿态微调超参起点（MVP可复用经验配置）

- **模型**：优先n/s尺寸，以保证FPS；输入分辨率imgsz=640作为起点（再按显存/速度下调到512或更低）。

- **迁移学习**：加载预训练pose权重，先冻结Backbone前若干层再逐步解冻；Ultralytics配置提供freeze参数用于冻结层。

- **增广**：默认开启mosaic、random perspective、颜色抖动等；可根据动作场景（室内固定机位）适当降低强增广，避免"人体几何被严重破坏"影响关键点回归收敛。Ultralytics提供增广参数与augment实现参考。

### 评估指标与多人/遮挡处理

- **姿态评估**：COCO-Pose采用OKS（Object Keypoint Similarity）类指标并报告mAP^pose（50-95/50等）；Ultralytics COCO-Pose文档明确了OKS与数据划分，并给出不同模型大小的速度（CPU ONNX）和GPU（T4 TensorRT）延迟。

- **遮挡处理**：推荐三层策略叠加：
  1. 训练侧引入CrowdPose/PoseTrack等遮挡更强的数据；
  2. 推理侧引入跟踪与时序平滑（卡尔曼/一阶低通/滑动平均），减小单帧抖动；ByteTrack强调关联低分框用于缓解遮挡导致的丢失；
  3. 动作识别侧使用关键点置信度/可见性mask，让分类器"忽略不可靠关节"，或做缺失插值。

---

## 部署与实时系统设计

### 系统流程图（Mermaid）

```mermaid
flowchart LR
  A[摄像头/视频流采集] --> B[预处理<br>resize/normalize/letterbox]
  B --> C[YOLO Pose推理<br>bbox+keypoints]
  C --> D[后处理<br>NMS/关键点解码]
  D --> E[多人跟踪<br>ID关联]
  E --> F[关键点时序缓存<br>按ID维护滑窗]
  F --> G[动作分类器<br>>=8类]
  G --> H[事件与统计聚合<br>时长/次数/占比]
  H --> I[实时可视化<br>视频叠加+图表]
  H --> J[报告导出<br>CSV/JSON/HTML/PDF]
```

该流程依赖：OpenCV/VideoCapture完成采集，Ultralytics负责Pose推理与导出，ByteTrack完成多目标关联，前端通过WebSocket实时更新图表。

### 推理流水线与并发/延迟优化

#### 建议的工程流水线（线程/队列解耦）

- **Capture线程**：`cv2.VideoCapture`读取帧并打时间戳；OpenCV教程强调VideoCapture可用设备索引或文件/流作为输入。

- **Inference线程**：取最新帧或按队列顺序推理；GPU上建议FP16/INT8（可选）并尽量保持batch=1低延迟；Ultralytics支持导出ONNX/TensorRT且提供相关使用示例。

- **Postprocess线程**：关键点解码、跟踪更新、滑窗更新；Ultralytics PoseValidator说明关键点重排方式与OKS sigma配置。

- **UI推送线程**：通过WebSocket广播最新"渲染帧（可选）+统计增量+动作标签"；FastAPI提供WebSocket能力与测试示例。

#### 关键性能开关

- **输入分辨率**：从640降到512/448通常显著提升FPS（以精度换速度）；

- **Track频率**：姿态推理每帧运行；或"隔帧推理+中间帧跟踪/插值"降低算力；

- **后处理**：尽量避免Python层逐点循环，关键点特征用NumPy矢量化；

- **推理引擎**：
  - NVIDIA GPU优先TensorRT（更低延迟/更高吞吐，且支持FP16/INT8）。
  - CPU-only建议OpenVINO（提供吞吐/延迟优化提示与异步并行推理建议）。
  - 跨平台统一可用ONNX Runtime（Execution Provider框架支持CUDA/TensorRT等）。

### 部署平台对比表（以MVP为中心）

| 平台 | 优点 | 风险/限制 | 推荐推理栈 |
|------|------|-----------|------------|
| 笔记本CPU（无独显） | 部署简单、成本低 | 余量小，复杂动作+多人可能难稳≥15FPS | OpenVINO或ONNX Runtime（CPU EP）；必要时降分辨率/隔帧推理。 |
| 笔记本NVIDIA独显 | 最容易达成≥15FPS并留足动作分类余量 | 驱动/CUDA版本与TensorRT兼容性管理 | TensorRT engine 或 ONNX Runtime CUDA/TensorRT EP。 |
| 小型GPU服务器（如T4/A10） | 多路摄像头并发、可服务化 | 网络传输与多租户资源隔离 | TensorRT +（可选）Triton Server（模型仓库、调度与批处理）。 |
| 边缘设备（Jetson/AI PC/NPU） | 离线隐私友好、低带宽 | 兼容性与量化可能需要额外工程投入 | TensorRT（Jetson）或OpenVINO（Intel AI PC/NPU）。 |

> **速度参考**：Ultralytics COCO-Pose文档列出不同pose模型在CPU ONNX与T4 TensorRT上的推理延迟，有助于在MVP阶段选"n/s"模型锁定性能预算。

---

## 运动分类、统计与可视化交互设计

### 从关键点序列到动作标签的特征与分类器

#### 关键点预处理（强烈建议做）

- **坐标归一化**：以骨盆中心（左右髋中点）为原点；按躯干长度（肩-髋距离）或身高尺度归一化，降低距离与摄像头远近的影响。

- **置信度mask**：对低置信度关节降权或置空；结合Ultralytics的kpt_shape与objectness概念做mask。

- **时序平滑**：对关节角/速度做滑动平均，抑制抖动对分类器的不利影响。

#### 特征设计（MVP优先"可解释+轻量"）

- **姿态几何**：膝角、髋角、肘角、肩角；左右对称差；躯干倾角。

- **动态特征**：关键点速度/加速度（差分）；周期性（自相关/零交叉）。

- **空间关系**：手腕-肩、脚踝-髋的相对距离；落地/腾空可用脚踝y值变化与置信度辅助。

#### 分类器设计两条路线（可并行）

- **规则基线（零训练/快速交付）**：基于角度阈值与状态机识别深蹲、俯卧撑、仰卧起坐等"重复动作"，输出次数与节律；用于MVP演示与数据校验。

- **学习模型（推荐作为MVP主线）**：
  - **轻量TCN/GRU（自研）**：输入[T,17,feat]→输出8类softmax；训练快、易部署。
  - **ST-GCN**：将骨架视为图结构学习时空模式；经典骨架动作识别基线。
  - **PoseC3D（PoseConv3D）**：将骨架序列转为3D热图体，3D-CNN学习时空特征；论文指出其相对GCN在噪声鲁棒性与跨数据集泛化方面的优势，并可处理多人。

### 至少八类动作定义与时间窗口

建议先定义"互斥且可观测"的8类，并给出窗口策略（以15 FPS为例）：

| 动作类别 | 时间窗口 | 关键特征 |
|----------|----------|----------|
| 站立/行走 | T=32帧（约2.1s） | 低频动作，强调稳定性 |
| 跑步 | T=32–48帧（2–3.2s） | 强调周期性与脚踝速度 |
| 跳跃 | T=16–24帧（1–1.6s） | 强调腾空瞬态 |
| 深蹲 | T=32–64帧（2–4s） | 强调膝角周期 |
| 弓步 | T=32–64帧 | 强调左右腿非对称与髋/膝角组合 |
| 俯卧撑 | T=32–64帧 | 强调肘角与躯干高度变化 |
| 仰卧起坐 | T=32–64帧 | 强调躯干卷曲与肩-髋相对位移 |
| 挥臂 | T=16–32帧 | 强调手腕-肩的快速摆动与角速度 |

对"站立/行走"是否合并取决于动作业务定义；MVP阶段可先合并成一类"静态/低速移动"，后续再细分。骨架动作识别的时空建模思想可参考ST-GCN及相关框架实现。

### 统计指标与可视化界面原型

#### 统计指标（按person_id与全局两层）

- 各动作累计时长（秒）、占比（%）；
- 动作切换次数与平均持续时长（用于"状态稳定性"）；
- 重复动作次数（深蹲/俯卧撑/仰卧起坐）：基于角度阈值的上下沿检测（状态机）；
- 置信度质量：关键点平均置信度、丢点率（用于提示遮挡/误检）。

#### 实时界面原型（MVP推荐）

- **左侧**：实时视频（骨架叠加、bbox、person_id、动作标签/置信度）。
- **右上**：当前动作分布（堆叠条形/饼图）。
- **右中**：时间轴（最近N分钟动作标签序列的"条带图/甘特图"）。
- **右下**：重复次数与节律（折线：角度曲线；计数器：次数）。

图表实现：ECharts可提供丰富图表并支持Canvas/SVG渲染与实时数据更新；Plotly便于在Python侧生成交互HTML并导出静态图片/PDF用于报告。

#### 导出格式

- **原始事件**：JSONL（每条状态变更一行）
- **聚合统计**：CSV（按人/按日/按区间）
- **报告**：HTML（Plotly交互）+ PDF（静态归档）

---

## 最小Demo实现清单、代码结构、里程碑与风险

### MVP代码结构建议

```text
pose_action_mvp/
  README.md
  pyproject.toml
  configs/
    pose_dataset.yaml          # Ultralytics Pose数据集配置（kpt_shape等）
    pose_train.yaml            # 训练超参（augment/loss权重/冻结策略）
    action_labels.yaml         # 8+类动作定义、颜色、阈值（规则基线用）
  src/
    app/
      main_fastapi.py          # WebSocket + REST（报表导出、会话管理）
      schemas.py               # Pydantic数据结构：PoseFrame, ActionEvent, Stats
    vision/
      capture.py               # OpenCV采集/解码
      pose_infer.py            # Ultralytics YOLO Pose推理封装（pt/onnx/engine）
      tracker.py               # ByteTrack封装（bbox->id）
      overlay.py               # 画骨架、画标签、编码推流帧
    action/
      features.py              # 关键点归一化、角度/速度特征
      classifier.py            # TCN/GRU/ST-GCN接口；加载权重推理
      heuristics.py            # 规则基线：计数/状态机（可选）
      window.py                # 滑窗缓存（按id）
    analytics/
      stats.py                 # 时长/次数/占比/切换统计
      exporter.py              # 导出CSV/JSON/HTML/PDF
    ui/
      streamlit_app.py         # 快速演示UI（可选）
  tests/
    test_pose_parse.py         # 关键点输出shape/范围
    test_windowing.py          # 滑窗与丢帧
    test_ws.py                 # WebSocket测试（FastAPI TestClient）
```

FastAPI的WebSocket测试可直接用其TestClient示例思路落地；对实时系统回归很关键。

### 关键命令、配置与代码片段

#### 环境依赖（示例）

```bash
# Python环境（示例）
python -m venv .venv
source .venv/bin/activate

pip install -U ultralytics opencv-python numpy pandas
pip install -U fastapi uvicorn[standard] pydantic
pip install -U plotly

# 可选：加速与增强
pip install -U onnxruntime-gpu        # 有NVIDIA GPU时
pip install -U openvino              # CPU/Intel平台加速时
pip install -U albumentations        # 高级增广时
pip install -U streamlit streamlit-webrtc  # UI原型时
```

Ultralytics提供pip安装与Pose训练/导出示例，且其导出模式支持ONNX/TensorRT/OpenVINO等格式。

#### 姿态数据集YAML（示例：自定义数据）

```yaml
# configs/pose_dataset.yaml
path: datasets/my_pose
train: images/train
val: images/val

names:
  0: person

kpt_shape: [17, 3]   # 17关键点，3维(x,y,vis/score)
```

kpt_shape与YOLO Pose训练/数据格式在Ultralytics COCO-Pose与Pose数据集文档中有明确说明。

#### 标注格式转换（COCO→YOLO Pose）

```python
from ultralytics.data.converter import convert_coco

convert_coco(labels_dir="path/to/coco/annotations/", use_keypoints=True)
```

该转换工具在Ultralytics Pose数据集文档中给出。

#### 训练姿态模型（迁移学习微调）

```bash
# CLI示例（Task=pose）
yolo pose train model=yolo26n-pose.pt data=configs/pose_dataset.yaml imgsz=640 epochs=50 batch=16 device=0
```

Ultralytics Pose任务文档给出训练与导出示例。

#### 导出推理引擎（ONNX / TensorRT）

```bash
yolo export model=runs/pose/train/weights/best.pt format=onnx
yolo export model=runs/pose/train/weights/best.pt format=engine half=True
```

Ultralytics导出模式文档说明支持ONNX/TensorRT等多格式，并给出示例与导出参数（dynamic、int8等）。

#### 实时推理主循环（伪代码+关键点解析要点）

```python
cap = VideoCapture(0)
pose_model = load_pose_model("yolo26n-pose.pt or .onnx or .engine")
tracker = ByteTrack()
buffers = SlidingWindowByID(T=32)

while True:
    frame = cap.read()
    dets = pose_model.infer(frame)  # bbox + keypoints
    tracks = tracker.update(dets.bboxes, dets.scores)
    for trk in tracks:
        kpts = dets.keypoints[trk.det_index]  # shape: [17,3]
        buffers[trk.id].append(kpts, t=timestamp)
        if buffers[trk.id].is_ready():
            x = featurize(buffers[trk.id])
            action = action_model.predict(x)
            stats.update(trk.id, action, timestamp)
    ui.push(frame_with_overlay, stats_snapshot)
```

关键点在Ultralytics内部会从预测"extra字段"重排成`(-1, *kpt_shape)`，工程上应按kpt_shape统一解析与后续特征提取。

### MVP测试用例（最小但关键）

- **正确性**：关键点shape与数值范围（0–1归一化或像素坐标，按实际API约定）；低置信度关节mask是否生效。

- **时序稳定性**：丢帧/延迟抖动下滑窗是否仍按时间戳排序；动作切换抖动（频繁翻转）是否被平滑/滞后策略抑制。

- **WebSocket稳定性**：多客户端订阅、断开重连；FastAPI官方提供WebSocket与测试指导。

- **性能回归**：在固定视频上统计端到端FPS、P95延迟；更换推理引擎（pt→onnx→engine）性能变化。Ultralytics导出模式强调不同导出格式的性能差异与优化方向。

### 时间估算与里程碑（以单人/小团队MVP为尺度）

| 阶段 | 时间估算 | 主要任务 |
|------|----------|----------|
| 第一阶段 | 约3–5天 | 打通"摄像头→YOLO Pose→骨架叠加→FPS基线"；完成ONNX导出与本地推理；初版UI（Streamlit或FastAPI+简单前端）。 |
| 第二阶段 | 约5–10天 | 接入跟踪（ByteTrack）与滑窗动作分类（先规则后模型）；完成8类动作定义与基础统计；导出CSV/HTML报告。 |
| 第三阶段 | 约10–20天 | 采集自有数据并微调姿态模型；训练动作分类器（TCN/GRU/ST-GCN/PoseC3D）；推理侧TensorRT/OpenVINO优化；完善UI交互与PDF归档。 |

### 风险与改进方向

#### 性能与实时性风险

- 多人+高分辨率可能压垮CPU-only；应优先选择小模型并启用ONNX/OpenVINO或GPU TensorRT路线。

- Python后处理（逐点循环、画图）可能成为瓶颈；需矢量化与"仅对显示帧做渲染"。

#### 精度与泛化风险

- 服饰遮挡、摄像头俯视/仰视导致关键点偏移；应通过CrowdPose/PoseTrack与域内数据微调提升鲁棒性。

- 自定义关键点数量/可见性标注会影响loss与OKS sigma，需调pose/kobj/rle权重并验证收敛性；Ultralytics配置与loss参考可直接支撑该调参。

#### 数据偏差与可解释性风险

- 动作类别定义不一致导致标注噪声；建议先用规则基线对数据进行"可视化质检"，再进入模型训练。

#### 隐私与合规风险

- 摄像头数据属于高敏感输入；MVP应默认本地处理、仅保存关键点与统计结果（不保存原视频或默认关闭），并提供"脱敏模式"（只输出骨架）。

#### 可持续改进方向（从MVP到可商用）

- 采用PoseTrack风格的"视频一致性训练/评测"，提升跟踪与遮挡稳定性；

- 动作识别升级到PoseC3D或更强的骨架时空模型，提升对关键点噪声的鲁棒性；

- 推理服务化：引入Triton（多模型、动态批处理、模型仓库），支持多路摄像头与多租户。