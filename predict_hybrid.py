"""
Predict script for Hybrid Hand Pose + Vision Model
使用混合模型进行实时动作识别
"""
import os
import sys
import argparse
import torch
import torch.nn.functional as F
import cv2
import numpy as np
import time
from PIL import Image
import torchvision.transforms.functional as TF

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DEVICE, CLASSES, IMAGE_SIZE, NUM_FRAMES
from model_handpose import SimpleHybridModel
from hand_detector import HandDetector

TARGET_SIZE = IMAGE_SIZE

def preprocess_image(frame_bgr):
    """预处理图像用于模型输入"""
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_pil = img_pil.resize((TARGET_SIZE, TARGET_SIZE))
    img_tensor = TF.to_tensor(img_pil)
    img_tensor = TF.normalize(img_tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return img_tensor


@torch.no_grad()
def predict_camera(model, device):
    """实时摄像头预测"""
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return
    
    detector = HandDetector()
    
    buffer_images = []
    buffer_landmarks = []
    pred_label = "Waiting for hand..."
    pred_color = (0, 165, 255)
    all_probs = None
    last_infer = 0
    last_all_boxes = None
    last_landmarks = None
    frame_count = 0
    
    print("=" * 60)
    print("  Hybrid Hand Pose Recognition - Live Mode")
    print("=" * 60)
    print("  Tips:")
    print("    - Put hand(s) in frame")
    print("    - Wait for frames to collect")
    print("    - Make cooking actions")
    print("    - Press q to exit")
    print("=" * 60)
    print(f"  Classes: {', '.join(CLASSES)}")
    print("=" * 60)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read frame")
            break
        
        h, w = frame.shape[:2]
        
        # 手部检测
        contours = detector.detect_hands(frame)
        boxes = detector.get_hand_bounding_box(frame, contours)
        
        frame_count += 1
        
        if boxes:
            # 提取手部区域
            hand_region = detector.extract_hand_region(frame, boxes[0])
            
            # 处理图像
            img_tensor = preprocess_image(hand_region)
            buffer_images.append(img_tensor)
            
            # 提取关键点
            if contours and hasattr(contours[0], 'hand_info'):
                landmarks = contours[0].hand_info['landmarks']
                landmarks_tensor = torch.FloatTensor(landmarks).view(-1)  # (63,)
                buffer_landmarks.append(landmarks_tensor)
            
            if len(buffer_images) > NUM_FRAMES * 2:
                buffer_images = buffer_images[-NUM_FRAMES * 2:]
                buffer_landmarks = buffer_landmarks[-NUM_FRAMES * 2:]
        
        # 推理
        now = time.time()
        if len(buffer_images) >= NUM_FRAMES and now - last_infer > 0.5:
            # 准备输入
            images = torch.stack(buffer_images[-NUM_FRAMES:])  # (T, 3, H, W)
            
            # 处理关键点
            if buffer_landmarks:
                landmarks = torch.stack(buffer_landmarks[-NUM_FRAMES:])  # (T, 63)
            else:
                landmarks = torch.zeros(NUM_FRAMES, 63)
            
            # 移动到设备
            images = images.unsqueeze(0).to(device)  # (1, T, 3, H, W)
            landmarks = landmarks.unsqueeze(0).to(device)  # (1, T, 63)
            
            # 推理
            logits = model(landmarks, images)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
            
            # 更新预测结果
            top_idx = probs.argmax()
            conf = probs[top_idx]
            pred_label = f"{CLASSES[top_idx]}: {conf * 100:.0f}%"
            
            if conf > 0.6:
                pred_color = (0, 255, 0)
            else:
                pred_color = (0, 255, 255)
            
            all_probs = probs
            last_infer = now
            last_all_boxes = boxes
            last_landmarks = contours
        
        # 显示
        display = frame.copy()
        
        if last_all_boxes is not None:
            for box_idx, box in enumerate(last_all_boxes):
                display = detector.draw_bounding_box(
                    display, box, f"Hand {box_idx + 1}"
                )
            display = detector.draw_landmarks(display)
        
        # 绘制预测结果
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (w, 180), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, display, 0.4, 0, display)
        
        if buffer_images:
            cv2.putText(display, pred_label, (20, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, pred_color, 3)
            
            if all_probs is not None:
                y0 = 85
                bar_w = min(150, w // 4)
                for i, (cls, p) in enumerate(zip(CLASSES, all_probs)):
                    bx = 20 + i * (bar_w + 10)
                    if bx + bar_w > w - 10:
                        break
                    cv2.rectangle(display, (bx, y0), (bx + bar_w, y0 + 18), (60, 60, 60), -1)
                    fill = int(p * bar_w)
                    if fill > 0:
                        color = (0, 255, 0) if i == all_probs.argmax() else (100, 200, 100)
                        cv2.rectangle(display, (bx, y0), (bx + fill, y0 + 18), color, -1)
                    cv2.putText(display, f"{cls}", (bx + 3, y0 + 14), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                    cv2.putText(display, f"{p*100:.0f}%", (bx + 3, y0 + 32), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        else:
            cv2.putText(display, "Put hand(s) in frame", (20, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        
        frame_info = f"Frame: {frame_count} | Buffer: {len(buffer_images)}/{NUM_FRAMES}"
        cv2.putText(display, frame_info, (20, 165), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        cv2.imshow('Hybrid Hand Pose Recognition', display)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()


def main():
    parser = argparse.ArgumentParser(description='Hybrid Hand Pose Recognition')
    parser.add_argument('--cpu', action='store_true', help='Force CPU usage')
    args = parser.parse_args()
    
    device = torch.device('cpu') if args.cpu else DEVICE
    print(f"\nLoading hybrid model... (device={device})")
    
    # 检查模型文件
    model_file = os.path.join(os.path.dirname(__file__), 'models', 'hybrid_model.pth')
    if not os.path.exists(model_file):
        print(f"Error: Model not found at {model_file}")
        print("Please run train_hybrid.py first to train the model!")
        return
    
    # 加载模型
    model = SimpleHybridModel(
        num_classes=len(CLASSES),
        num_frames=NUM_FRAMES,
        d_model=128,
        nhead=4,
        num_layers=2,
        dropout=0.0
    ).to(device)
    
    model.load_state_dict(torch.load(model_file, map_location=device, weights_only=True))
    model.eval()
    print(f"Model loaded, classes: {CLASSES}")
    
    # 开始预测
    predict_camera(model, device)


if __name__ == '__main__':
    main()
