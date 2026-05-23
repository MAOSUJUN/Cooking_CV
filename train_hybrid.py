"""
Training script for Hybrid Hand Pose + Vision Model
"""
import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DEVICE, NUM_CLASSES, NUM_FRAMES, IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS
from model_handpose import SimpleHybridModel, save_hybrid_model
from dataset_hybrid import SimpleHybridDataset, collate_hybrid_batch


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
    for images, landmarks, labels in pbar:
        # 移动到设备
        images = images.to(device)
        landmarks = landmarks.to(device)
        labels = labels.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(landmarks, images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    return total_loss / len(train_loader), 100. * correct / total


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        for images, landmarks, labels in pbar:
            images = images.to(device)
            landmarks = landmarks.to(device)
            labels = labels.to(device)
            
            outputs = model(landmarks, images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    return total_loss / len(val_loader), 100. * correct / total


def main():
    parser = argparse.ArgumentParser(description='Train Hybrid Hand Pose Model')
    parser.add_argument('--epochs', type=int, default=80, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--cpu', action='store_true', help='Force CPU usage')
    args = parser.parse_args()
    
    device = torch.device('cpu') if args.cpu else DEVICE
    print(f"\n{'='*60}")
    print("Hybrid Hand Pose Model Training")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"{'='*60}\n")
    
    # 数据路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_dir = os.path.join(base_dir, 'data', 'train_hybrid')
    val_dir = os.path.join(base_dir, 'data', 'val_hybrid')
    
    # 检查数据是否存在
    if not os.path.exists(train_dir):
        print(f"Error: Training data not found at {train_dir}")
        print("Please run hybrid_collector.py first to collect data!")
        return
    
    # 加载数据集
    print("Loading datasets...")
    train_dataset = SimpleHybridDataset(
        train_dir, 
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE
    )
    
    val_dataset = SimpleHybridDataset(
        val_dir,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE
    )
    
    if len(train_dataset) == 0:
        print("Error: No training samples found!")
        return
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True if device.type == 'cuda' else False,
        collate_fn=collate_hybrid_batch
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True if device.type == 'cuda' else False,
        collate_fn=collate_hybrid_batch
    )
    
    # 创建模型
    print("\nCreating model...")
    model = SimpleHybridModel(
        num_classes=NUM_CLASSES,
        num_frames=NUM_FRAMES,
        d_model=128,
        nhead=4,
        num_layers=2,
        dropout=0.3
    ).to(device)
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs,
        eta_min=1e-6
    )
    
    # 训练循环
    best_val_acc = 0
    print(f"\n{'='*60}")
    print("Starting training...")
    print(f"{'='*60}\n")
    
    for epoch in range(1, args.epochs + 1):
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # 验证
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # 学习率调整
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        # 打印结果
        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"Learning Rate: {current_lr:.6f}")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_hybrid_model(model, 'hybrid_model.pth')
            print(f"*** Best model saved! (Val Acc: {best_val_acc:.2f}%) ***")
        
        print("-" * 60)
    
    print(f"\n{'='*60}")
    print("Training completed!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: models/hybrid_model.pth")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
