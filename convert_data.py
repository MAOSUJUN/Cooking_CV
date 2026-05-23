"""
Convert old video data to hybrid format (.npz)
Reuse existing video data to create hybrid data
"""
import os
import sys
import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hand_detector import HandDetector
from config import IMAGE_SIZE, NUM_FRAMES, CLASSES

def convert_video_to_hybrid(video_path, output_dir, class_name, detector):
    """Convert a single video to hybrid .npz format"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Count existing files
    existing_files = [f for f in os.listdir(output_dir) if f.startswith(class_name)]
    output_idx = len(existing_files)
    output_path = os.path.join(output_dir, f"{class_name}_{output_idx}.npz")
    
    # Read video
    cap = cv2.VideoCapture(video_path)
    frames = []
    landmarks_list = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect hands
        contours = detector.detect_hands(frame)
        boxes = detector.get_hand_bounding_box(frame, contours)
        
        if boxes:
            # Extract hand region
            hand_region = detector.extract_hand_region(frame, boxes[0])
            hand_region = cv2.resize(hand_region, (IMAGE_SIZE, IMAGE_SIZE))
            hand_rgb = cv2.cvtColor(hand_region, cv2.COLOR_BGR2RGB)
            frames.append(hand_rgb)
            
            # Extract landmarks
            if contours and len(contours) > 0 and hasattr(contours[0], 'hand_info'):
                landmarks = contours[0].hand_info['landmarks']
                landmarks_list.append(landmarks)
            else:
                # If no landmarks, use zeros
                landmarks_list.append(np.zeros((21, 3), dtype=np.float32))
    
    cap.release()
    
    # Make sure lengths match
    min_len = min(len(frames), len(landmarks_list))
    if min_len < 5:
        print(f"Warning: Not enough valid frames in {video_path}")
        return False
    
    # Trim to same length
    frames = frames[:min_len]
    landmarks_list = landmarks_list[:min_len]
    
    # Convert to numpy arrays
    images_array = np.array(frames, dtype=np.uint8)
    landmarks_array = np.array(landmarks_list, dtype=np.float32)
    label = CLASSES.index(class_name)
    
    # Save
    np.savez_compressed(
        output_path,
        image=images_array,
        landmarks=landmarks_array,
        label=label
    )
    
    print(f"Converted {os.path.basename(video_path)} -> {len(frames)} frames")
    return True

def convert_directory(source_dir, output_dir, detector):
    """Convert all videos in a directory"""
    total_converted = 0
    
    for class_name in CLASSES:
        class_source_dir = os.path.join(source_dir, class_name)
        class_output_dir = os.path.join(output_dir, class_name)
        
        if not os.path.exists(class_source_dir):
            continue
        
        print(f"\nConverting {class_name}...")
        video_files = [f for f in os.listdir(class_source_dir) if f.endswith('.mp4')]
        
        for video_file in tqdm(video_files, desc=class_name):
            video_path = os.path.join(class_source_dir, video_file)
            if convert_video_to_hybrid(video_path, class_output_dir, class_name, detector):
                total_converted += 1
    
    return total_converted

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("="*60)
    print("Converting old video data to hybrid format")
    print("="*60)
    
    # Initialize detector once
    print("\nInitializing hand detector...")
    detector = HandDetector()
    
    # Convert training data
    source_train = os.path.join(base_dir, 'data', 'train')
    output_train = os.path.join(base_dir, 'data', 'train_hybrid')
    if os.path.exists(source_train):
        print("\nConverting training data...")
        train_count = convert_directory(source_train, output_train, detector)
        print(f"Converted {train_count} training samples")
    
    # Convert validation data
    source_val = os.path.join(base_dir, 'data', 'val')
    output_val = os.path.join(base_dir, 'data', 'val_hybrid')
    if os.path.exists(source_val):
        print("\nConverting validation data...")
        val_count = convert_directory(source_val, output_val, detector)
        print(f"Converted {val_count} validation samples")
    
    # Cleanup
    detector.close()
    
    print("\n" + "="*60)
    print("Conversion complete!")
    print("="*60)

if __name__ == '__main__':
    main()
