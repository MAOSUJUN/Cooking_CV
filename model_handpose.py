"""
Cooking CV - Hybrid Hand Pose + Vision Model
Architecture: MediaPipe Keypoints + Lightweight CNN + LSTM

Combining:
- MediaPipe hand landmarks (63D per hand)
- Lightweight CNN for visual features
- LSTM for temporal modeling
- Late fusion for action classification
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import os

from config import NUM_CLASSES, MODEL_DIR, NUM_FRAMES


class HandPoseEncoder(nn.Module):
    """
    Encode MediaPipe hand landmarks into feature vectors.
    Input: (B, T, 63) - 16 frames × 21 keypoints × 3 coords
    Output: (B, T, 64) - Encoded pose features
    """
    def __init__(self, input_dim=63, hidden_dim=128, output_dim=64):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim, output_dim),
        )
    
    def forward(self, x):
        # x: (B, T, 63)
        return self.encoder(x)  # (B, T, 64)


class LightweightVisualEncoder(nn.Module):
    """
    Lightweight CNN encoder for hand region images.
    Input: (B*T, 3, 224, 224)
    Output: (B, T, 64)
    """
    def __init__(self, output_dim=64):
        super().__init__()
        
        self.cnn = nn.Sequential(
            # Block 1: 224 -> 112
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),  # 112 -> 56
            
            # Block 2: 56 -> 28
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),  # 28 -> 14
            
            # Block 3: 14 -> 7
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),  # 7 -> 3
            
            # Block 4: 3 -> 1
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),  # Global pooling
        )
        
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
        )
    
    def forward(self, x):
        B, T, C, H, W = x.shape
        # Merge batch and time
        x = x.view(B * T, C, H, W)
        
        # CNN features
        features = self.cnn(x)  # (B*T, 256, 1, 1)
        features = self.projection(features)  # (B*T, 64)
        
        # Reshape back
        features = features.view(B, T, -1)  # (B, T, 64)
        return features


class TemporalFusionModule(nn.Module):
    """
    Temporal modeling with LSTM + attention.
    Input: (B, T, 128) - Concatenated pose + visual features
    Output: (B, num_classes)
    """
    def __init__(self, input_dim=128, hidden_dim=128, num_layers=2, num_classes=5, dropout=0.3):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, num_classes),
        )
    
    def forward(self, x):
        # x: (B, T, 128)
        lstm_out, _ = self.lstm(x)  # (B, T, hidden*2)
        
        # Attention weights
        attn_weights = self.attention(lstm_out)  # (B, T, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # Weighted sum
        weighted = torch.sum(lstm_out * attn_weights, dim=1)  # (B, hidden*2)
        
        return self.classifier(weighted)  # (B, num_classes)


class HybridHandPoseModel(nn.Module):
    """
    Hybrid model combining MediaPipe keypoints and visual features.
    
    Input:
        pose: (B, T, 63) - MediaPipe hand landmarks
        image: (B, T, 3, 224, 224) - Hand region images
    
    Output:
        (B, num_classes) - Action predictions
    """
    def __init__(self, 
                 num_classes=NUM_CLASSES, 
                 num_frames=NUM_FRAMES,
                 pose_dim=63,
                 hidden_dim=128,
                 lstm_layers=2,
                 dropout=0.3):
        super().__init__()
        
        self.num_frames = num_frames
        
        # Pose encoder (MediaPipe keypoints)
        self.pose_encoder = HandPoseEncoder(
            input_dim=pose_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim
        )
        
        # Visual encoder (Lightweight CNN)
        self.visual_encoder = LightweightVisualEncoder(output_dim=hidden_dim)
        
        # Temporal fusion with LSTM
        self.temporal_fusion = TemporalFusionModule(
            input_dim=hidden_dim * 2,  # 64 (pose) + 64 (visual)
            hidden_dim=hidden_dim,
            num_layers=lstm_layers,
            num_classes=num_classes,
            dropout=dropout
        )
    
    def forward(self, pose, image):
        """
        Args:
            pose: (B, T, 63) - Hand landmarks
            image: (B, T, 3, 224, 224) - Hand images
        
        Returns:
            (B, num_classes) - Action logits
        """
        # Encode pose features
        pose_features = self.pose_encoder(pose)  # (B, T, 64)
        
        # Encode visual features
        visual_features = self.visual_encoder(image)  # (B, T, 64)
        
        # Concatenate features
        fused = torch.cat([pose_features, visual_features], dim=-1)  # (B, T, 128)
        
        # Temporal modeling and classification
        output = self.temporal_fusion(fused)  # (B, num_classes)
        
        return output


class SimpleHybridModel(nn.Module):
    """
    Simpler version without LSTM - uses Transformer encoder.
    Better for parallel training.
    """
    def __init__(self, 
                 num_classes=NUM_CLASSES, 
                 num_frames=NUM_FRAMES,
                 pose_dim=63,
                 d_model=128,
                 nhead=4,
                 num_layers=2,
                 dropout=0.3):
        super().__init__()
        
        self.num_frames = num_frames
        
        # Pose encoder
        self.pose_encoder = HandPoseEncoder(
            input_dim=pose_dim,
            hidden_dim=d_model,
            output_dim=d_model
        )
        
        # Visual encoder
        self.visual_encoder = LightweightVisualEncoder(output_dim=d_model)
        
        # Position encoding
        self.pos_encoder = self._get_positional_encoding(d_model, num_frames)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model * 2,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, num_classes),
        )
    
    def _get_positional_encoding(self, d_model, max_len):
        pe = torch.zeros(max_len, d_model * 2)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model * 2, 2).float() * (-math.log(10000.0) / (d_model * 2)))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return nn.Parameter(pe.unsqueeze(0), requires_grad=False)
    
    def forward(self, pose, image):
        B, T, _, _, _ = image.shape
        
        # Encode features
        pose_feat = self.pose_encoder(pose)  # (B, T, 128)
        visual_feat = self.visual_encoder(image)  # (B, T, 128)
        
        # Concatenate
        x = torch.cat([pose_feat, visual_feat], dim=-1)  # (B, T, 256)
        
        # Add positional encoding
        x = x + self.pos_encoder[:, :T, :]
        
        # Transformer
        x = self.transformer(x)  # (B, T, 256)
        
        # Mean pooling
        x = x.mean(dim=1)  # (B, 256)
        
        return self.head(x)


def load_hybrid_model(filename='hybrid_model.pth', device='cpu'):
    """Load the hybrid model"""
    model = SimpleHybridModel()
    path = os.path.join(MODEL_DIR, filename)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        print(f"[Model] Loaded hybrid model from {path}")
    else:
        print(f"[Model] Warning: {path} not found, using random weights")
    return model


def save_hybrid_model(model, filename='hybrid_model.pth'):
    """Save the hybrid model"""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, filename)
    torch.save(model.state_dict(), path)
    print(f"[Model] Saved hybrid model to {path}")
