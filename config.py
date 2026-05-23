"""
Cooking CV - 配置文件
GPU: RTX 5070 Ti Laptop GPU (12GB VRAM, CUDA 12.8)
解释器: C:/Users/24252/PycharmProjects/PythonProject1/.venv1/Scripts/python.exe
"""
import os
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR  = os.path.join(BASE_DIR, 'data')
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR   = os.path.join(DATA_DIR, 'val')
TEST_DIR  = os.path.join(DATA_DIR, 'test')
MODEL_DIR  = os.path.join(BASE_DIR, 'models')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

# ---------- 类别 ----------
CLASSES = ['cutting', 'plating', 'seasoning', 'wok_toss', 'grabbing']
NUM_CLASSES = len(CLASSES)

# ---------- 视频 / 帧 ----------
IMAGE_SIZE = 224          # 输入分辨率
NUM_FRAMES = 16           # 每个 clip 采样帧数

# ---------- 训练超参 ----------
BATCH_SIZE   = 8          # 12GB VRAM 下 clip 批次（每条 clip = 16 帧）
NUM_EPOCHS   = 80
LEARNING_RATE = 1e-4      # 预训练骨干用小 lr
WEIGHT_DECAY  = 1e-4

# ---------- DataLoader ----------
# Windows 下多进程 DataLoader 注意 spawn 模式；先用 2 workers 安全起步
NUM_WORKERS  = 2
PIN_MEMORY   = True       # GPU 加速 Host→Device 传输

# ---------- AMP 混合精度 ----------
USE_AMP = True            # 在 RTX 5070 Ti 上开启 bf16/fp16 加速

# ---------- 设备 ----------
def get_device():
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        dev = torch.device('cuda')
        print(f"[Config] GPU: {torch.cuda.get_device_name(0)}  "
              f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
        return dev
    print("[Config] 使用 CPU")
    return torch.device('cpu')

DEVICE = get_device()
