"""
Hybrid Dataset for Hand Pose + Vision Model
加载并预处理混合数据
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from PIL import Image

from config import NUM_FRAMES, IMAGE_SIZE


class HybridVideoDataset(Dataset):
    """
    Hybrid dataset that returns both pose and image data.
    
    Returns:
        pose: (T, 21, 3) - Hand landmarks
        image: (T, 3, H, W) - Hand images
        label: int - Class label
    """
    
    def __init__(self, data_dir, num_frames=NUM_FRAMES, image_size=IMAGE_SIZE, 
                 transform=None, normalize_landmarks=True):
        """
        Args:
            data_dir: Path to train_hybrid or val_hybrid directory
            num_frames: Number of frames to sample per video
            image_size: Size to resize images to
            transform: Optional transforms for images
            normalize_landmarks: Whether to normalize landmarks to [0, 1]
        """
        self.data_dir = data_dir
        self.num_frames = num_frames
        self.image_size = image_size
        self.transform = transform
        self.normalize_landmarks = normalize_landmarks
        
        # 收集所有样本文件
        self.samples = []
        self.class_to_idx = {'cutting': 0, 'plating': 1, 'seasoning': 2, 
                           'wok_toss': 3, 'grabbing': 4}
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        
        if os.path.exists(data_dir):
            for class_name in os.listdir(data_dir):
                class_dir = os.path.join(data_dir, class_name)
                if os.path.isdir(class_dir):
                    for filename in os.listdir(class_dir):
                        if filename.endswith('.npz'):
                            self.samples.append({
                                'path': os.path.join(class_dir, filename),
                                'class': class_name,
                                'label': self.class_to_idx[class_name]
                            })
        
        print(f"[Dataset] Loaded {len(self.samples)} samples from {data_dir}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 加载数据
        data = np.load(sample['path'])
        images = data['image']  # (T, H, W, 3)
        landmarks = data['landmarks']  # (T, 21, 3)
        label = data['label']
        
        # 采样帧
        total_frames = len(images)
        if total_frames >= self.num_frames:
            # 均匀采样
            indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        else:
            # 重复最后一帧
            indices = np.arange(total_frames)
            while len(indices) < self.num_frames:
                indices = np.append(indices, indices[-1])
        
        # 提取采样的帧
        sampled_images = images[indices]  # (T, H, W, 3)
        sampled_landmarks = landmarks[indices]  # (T, 21, 3)
        
        # 预处理图像
        processed_images = []
        for img in sampled_images:
            img_pil = Image.fromarray(img)
            
            # 缩放
            img_pil = img_pil.resize((self.image_size, self.image_size), Image.BILINEAR)
            
            # 转换为 tensor 并归一化
            img_tensor = TF.to_tensor(img_pil)  # (3, H, W)
            img_tensor = TF.normalize(img_tensor, [0.485, 0.456, 0.406], 
                                    [0.229, 0.224, 0.225])
            processed_images.append(img_tensor)
        
        images_tensor = torch.stack(processed_images, dim=0)  # (T, 3, H, W)
        
        # 预处理关键点
        landmarks_tensor = torch.FloatTensor(sampled_landmarks)  # (T, 21, 3)
        
        if self.normalize_landmarks:
            # 关键点已经在 [0, 1] 范围内（MediaPipe 原始坐标）
            # 但如果有超出范围的，进行裁剪
            landmarks_tensor = torch.clamp(landmarks_tensor, 0, 1)
        
        return {
            'image': images_tensor,
            'landmarks': landmarks_tensor,
            'label': torch.tensor(label, dtype=torch.long),
            'class': sample['class']
        }


class SimpleHybridDataset(Dataset):
    """
    Simplified version that processes data on-the-fly.
    Returns pose and image tensors ready for model input.
    """
    
    def __init__(self, data_dir, num_frames=16, image_size=224):
        self.data_dir = data_dir
        self.num_frames = num_frames
        self.image_size = image_size
        
        # 收集所有样本
        self.samples = []
        if os.path.exists(data_dir):
            for class_name in os.listdir(data_dir):
                class_dir = os.path.join(data_dir, class_name)
                if os.path.isdir(class_dir):
                    for filename in os.listdir(class_dir):
                        if filename.endswith('.npz'):
                            self.samples.append(
                                os.path.join(class_dir, filename)
                            )
        
        print(f"[Dataset] Found {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        # 加载数据
        data = np.load(self.samples[idx])
        images = data['image']  # (T, H, W, 3)
        landmarks = data['landmarks']  # (T, 21, 3)
        label = data['label']
        
        # 采样帧
        T = len(images)
        if T >= self.num_frames:
            indices = np.linspace(0, T - 1, self.num_frames, dtype=int)
        else:
            indices = np.arange(T)
            while len(indices) < self.num_frames:
                indices = np.append(indices, indices[-1])
        
        # 采样
        sampled_images = images[indices]
        sampled_landmarks = landmarks[indices]
        
        # 处理图像: (T, H, W, 3) -> (T, 3, H, W)
        tensors = []
        for img in sampled_images:
            img = Image.fromarray(img)
            img = img.resize((self.image_size, self.image_size))
            t = TF.to_tensor(img)
            t = TF.normalize(t, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            tensors.append(t)
        
        images_tensor = torch.stack(tensors)  # (T, 3, H, W)
        
        # 处理关键点: (T, 21, 3) -> (T, 63)
        landmarks_tensor = torch.FloatTensor(sampled_landmarks)
        landmarks_tensor = landmarks_tensor.view(self.num_frames, -1)  # (T, 63)
        
        return images_tensor, landmarks_tensor, torch.tensor(label)


def collate_hybrid_batch(batch):
    """Custom collate function for hybrid dataset"""
    # SimpleHybridDataset returns tuple (images, landmarks, labels)
    images = torch.stack([item[0] for item in batch])
    landmarks = torch.stack([item[1] for item in batch])
    labels = torch.tensor([item[2] for item in batch])
    
    return images, landmarks, labels
