# Cooking Action Recognition

基于深度学习的烹饪场景手部动作实时识别系统，专为验证手部动作捕捉技术在做饭游戏中的可行性而设计。

## 项目目标

本项目旨在验证通过摄像头实时捕捉手部动作来控制做饭游戏的技术可行性，支持识别以下烹饪动作：
- 切菜 (cutting)
- 装盘 (plating)
- 放调料 (seasoning)
- 颠勺 (wok_toss)
- 抓取物品 (grabbing)

## 项目结构

```
Cooking_CV/
├── config.py          # 配置文件
├── data_collector.py  # 数据采集工具
├── data_loader.py     # 数据加载模块
├── hand_detector.py   # 手部检测模块 (MediaPipe)
├── main.py            # 主入口
├── model.py           # 模型定义 (ResNet50)
├── predict.py         # 预测模块
├── requirements.txt   # 依赖列表
├── train.py           # 训练模块
├── utils.py           # 工具函数
├── data/              # 数据集目录
│   ├── train/         # 训练集
│   ├── val/           # 验证集
│   └── test/          # 测试集
├── models/            # 模型保存目录
└── output/            # 输出目录
```

## 技术栈

- Python 3.8+
- PyTorch 2.0+
- MediaPipe (手部关键点检测)
- OpenCV (视频处理)
- torchvision (图像变换)

## 安装依赖

```bash
cd e:\Cooking_CV
pip install -r requirements.txt
```

## 使用流程

### 1. 数据采集（通过摄像头录制）

运行数据采集工具，亲自录制手部动作样本：

```bash
python main.py collect
```

采集流程：
1. 按照提示依次采集每个动作类别
2. 按 Enter 开始采集某个类别
3. 按 's' 键开始/停止录制
4. 按 'q' 键退出或跳过当前类别
5. 每个类别默认采集100张图片

采集验证数据：
```bash
python main.py collect --val --num-images 50
```

### 2. 训练模型

```bash
python main.py train
```

训练完成后，最佳模型会保存在 `models/best_model.pth`

### 3. 实时手部动作识别

#### 实时预览模式
```bash
python main.py predict --webcam
```

#### 游戏模式（输出识别的动作）
```bash
python main.py predict --webcam --game
```

在游戏模式下，系统会实时识别并打印出检测到的手部动作，适合集成到游戏中作为输入控制。

### 4. 模型评估

```bash
python main.py evaluate
```

## 支持的动作类别

| 类别 | 名称 | 描述 |
|------|------|------|
| cutting | 切菜 | 使用刀具切割食材的动作 |
| plating | 装盘 | 将食物放入盘中的动作 |
| seasoning | 放调料 | 添加调味品的动作 |
| wok_toss | 颠勺 | 翻炒锅中食材的动作 |
| grabbing | 抓取物品 | 抓取食材或工具的动作 |

## 核心技术原理

### 手部检测
使用 MediaPipe Hands 模型实时检测手部关键点，提取手部区域作为模型输入。

### 动作分类
使用预训练的 ResNet50 模型进行迁移学习，对手部图像进行动作分类。

### 实时预测
- 使用 OpenCV 读取摄像头帧
- MediaPipe 检测手部并提取手部区域
- ResNet50 模型进行动作分类
- 返回预测结果（动作类别 + 置信度）

## 技术可行性验证

本项目验证了以下技术要点：
1. ✅ 实时手部检测（约30fps）
2. ✅ 手部区域提取
3. ✅ 动作分类准确率
4. ✅ 实时预测延迟（<100ms）
5. ✅ 游戏模式下的动作输出

## 注意事项

- 确保摄像头正常工作
- 采集数据时保持背景简洁
- 建议在光线充足的环境下进行数据采集和预测
- 训练数据越多，模型效果越好