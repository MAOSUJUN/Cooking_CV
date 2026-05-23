"""
Hybrid Data Collector for Hand Pose + Vision Model
同时保存手部关键点和裁剪图像
"""
import cv2
import os
import numpy as np
import time
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("Loading hand_detector...")
from hand_detector import HandDetector

CLASSES = ['cutting', 'plating', 'seasoning', 'wok_toss', 'grabbing']
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
TRAIN_DIR = os.path.join(DATA_DIR, 'train_hybrid')
VAL_DIR = os.path.join(DATA_DIR, 'val_hybrid')
TARGET_SIZE = 224


class HybridDataCollector:
    """收集混合数据：同时保存关键点和图像"""
    
    def __init__(self, save_dir=TRAIN_DIR):
        self.save_dir = save_dir
        self.detector = HandDetector()
        self.cap = None
    
    def create_class_dir(self, class_name):
        """创建类别目录"""
        class_dir = os.path.join(self.save_dir, class_name)
        if not os.path.exists(class_dir):
            os.makedirs(class_dir)
        return class_dir
    
    def count_existing_samples(self, class_name):
        """统计已存在的样本数"""
        class_dir = os.path.join(self.save_dir, class_name)
        if os.path.exists(class_dir):
            files = [f for f in os.listdir(class_dir) if f.endswith('.npz')]
            return len(files)
        return 0
    
    def record_sample(self, class_name, duration=5):
        """
        录制一个样本
        保存格式: .npz，包含:
            - 'image': (T, H, W, 3) - 裁剪的手部图像序列
            - 'landmarks': (T, 21, 3) - 关键点序列
            - 'label': int - 类别索引
        """
        class_dir = self.create_class_dir(class_name)
        sample_count = self.count_existing_samples(class_name)
        
        print(f"\nRecording {class_name} action")
        print(f"Existing samples: {sample_count}")
        print(f"Duration: {duration} seconds")
        print("Press 's' to start, 'q' to quit")
        
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Error: Cannot open camera")
            return
        
        recording = False
        frames_buffer = []
        landmarks_buffer = []
        start_time = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            contours = self.detector.detect_hands(frame)
            boxes = self.detector.get_hand_bounding_box(frame, contours)
            
            display = frame.copy()
            
            # 绘制手部检测结果
            if boxes:
                display = self.detector.draw_landmarks(display, contours)
                for i, box in enumerate(boxes):
                    display = self.detector.draw_bounding_box(display, box, f"Hand {i+1}")
            
            # UI 显示
            status = "Recording" if recording else "Ready"
            color = (0, 0, 255) if recording else (255, 0, 0)
            cv2.putText(display, f"Action: {class_name}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display, f"Status: {status}", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(display, f"Samples: {sample_count}", (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            
            if recording:
                elapsed = time.time() - start_time
                remaining = max(0, duration - elapsed)
                cv2.putText(display, f"Remaining: {int(remaining)}s", (10, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(display, f"Frames: {len(frames_buffer)}", (10, 190), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
                
                # 提取手部区域
                if boxes:
                    hand_region = self.detector.extract_hand_region(frame, boxes[0])
                    hand_region = cv2.resize(hand_region, (TARGET_SIZE, TARGET_SIZE))
                    hand_rgb = cv2.cvtColor(hand_region, cv2.COLOR_BGR2RGB)
                    frames_buffer.append(hand_rgb)
                    
                    # 提取关键点
                    if contours and hasattr(contours[0], 'hand_info'):
                        landmarks = contours[0].hand_info['landmarks']
                        landmarks_buffer.append(landmarks)
                
                if elapsed >= duration:
                    recording = False
                    break
            
            cv2.imshow('Hybrid Data Collector', display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('s') and not recording:
                recording = True
                start_time = time.time()
                frames_buffer = []
                landmarks_buffer = []
                print("Started recording...")
            
            elif key == ord('q'):
                break
        
        # 保存数据
        if frames_buffer and landmarks_buffer:
            # 确保长度一致
            min_len = min(len(frames_buffer), len(landmarks_buffer))
            frames_buffer = frames_buffer[:min_len]
            landmarks_buffer = landmarks_buffer[:min_len]
            
            # 转换为 numpy 数组
            image_sequence = np.array(frames_buffer, dtype=np.uint8)
            landmarks_sequence = np.array(landmarks_buffer, dtype=np.float32)
            label = CLASSES.index(class_name)
            
            # 保存
            filename = f'{class_name}_{sample_count}.npz'
            save_path = os.path.join(class_dir, filename)
            np.savez_compressed(
                save_path,
                image=image_sequence,
                landmarks=landmarks_sequence,
                label=label
            )
            print(f"Saved sample: {save_path}")
            print(f"  - Frames: {len(frames_buffer)}")
            print(f"  - Image shape: {image_sequence.shape}")
            print(f"  - Landmarks shape: {landmarks_sequence.shape}")
        
        self.cap.release()
        cv2.destroyAllWindows()
    
    def collect_all_classes(self, duration_per_sample=5, num_samples_per_class=5):
        """采集所有类别的数据"""
        print("=" * 60)
        print("Hybrid Data Collection Tool")
        print("=" * 60)
        print(f"Action classes: {CLASSES}")
        print(f"Samples per class: {num_samples_per_class}")
        print(f"Duration per sample: {duration_per_sample} seconds")
        print("=" * 60)
        
        for class_name in CLASSES:
            print(f"\n{'='*60}")
            print(f"Preparing to record: {class_name}")
            print(f"{'='*60}")
            input("Press Enter to start...")
            
            for i in range(num_samples_per_class):
                print(f"\n[Sample {i+1}/{num_samples_per_class}]")
                self.record_sample(class_name, duration_per_sample)
        
        print("\n" + "=" * 60)
        print("Collection completed!")
        print("=" * 60)


def main():
    print("Select data collection mode:")
    print("1. Collect training data")
    print("2. Collect validation data")
    choice = input("Select (1/2): ")
    
    collector = HybridDataCollector()
    
    if choice == '2':
        collector.save_dir = VAL_DIR
    
    print(f"\nData will be saved to: {collector.save_dir}")
    
    num_samples = int(input("Samples per class (default 5): ") or "5")
    duration = int(input("Duration per sample in seconds (default 5): ") or "5")
    
    collector.collect_all_classes(
        duration_per_sample=duration,
        num_samples_per_class=num_samples
    )


if __name__ == '__main__':
    main()
