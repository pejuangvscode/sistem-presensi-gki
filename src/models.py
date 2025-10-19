"""
MobileFaceNet Implementation
Optimized for face recognition with efficient architecture for mobile/edge devices.
"""

import torch
import torch.nn as nn
from typing import Optional


class Bottleneck(nn.Module):
    """MobileFaceNet Bottleneck Block with Inverted Residuals"""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int, expansion: int):
        super(Bottleneck, self).__init__()
        
        hidden_dim = in_channels * expansion
        self.use_residual = stride == 1 and in_channels == out_channels
        
        layers = []
        
        # Expansion layer (if needed)
        if expansion != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.PReLU(hidden_dim)
            ])
        
        # Depthwise + Pointwise layers
        layers.extend([
            # Depthwise convolution
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.PReLU(hidden_dim),
            # Pointwise convolution
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
        
        self.conv = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)


class MobileFaceNet(nn.Module):
    """
    MobileFaceNet: Efficient CNN for face recognition
    
    Paper: MobileFaceNets: Efficient CNNs for Accurate Real-time Face Verification on Mobile Devices
    """
    
    def __init__(self, embedding_size: int = 128, dropout: float = 0.0):
        super(MobileFaceNet, self).__init__()
        
        self.embedding_size = embedding_size
        
        # Initial convolution
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64)
        )
        
        # Depthwise separable convolution  
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 64, 3, 1, 1, groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64)
        )
        
        # Bottleneck blocks
        self.bottlenecks = nn.Sequential(
            # Stage 1: 5 bottleneck blocks (64 -> 64)
            Bottleneck(64, 64, 2, 2),    # Downsample
            Bottleneck(64, 64, 1, 2),
            Bottleneck(64, 64, 1, 2),
            Bottleneck(64, 64, 1, 2),
            Bottleneck(64, 64, 1, 2),
            
            # Stage 2: 6 bottleneck blocks (64 -> 128)  
            Bottleneck(64, 128, 2, 4),   # Downsample + expand
            Bottleneck(128, 128, 1, 2),
            Bottleneck(128, 128, 1, 2),
            Bottleneck(128, 128, 1, 2),
            Bottleneck(128, 128, 1, 2),
            Bottleneck(128, 128, 1, 2),
            
            # Stage 3: 1 bottleneck block (128 -> 128)
            Bottleneck(128, 128, 1, 4),
        )
        
        # Final convolution to increase channels
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 512, 1, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.PReLU(512)
        )
        
        # Global Average Pooling (more robust than fixed-size conv)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bn4 = nn.BatchNorm2d(512)
        
        # Final embedding layer
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.linear = nn.Linear(512, embedding_size, bias=False)
        self.bn5 = nn.BatchNorm1d(embedding_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (B, 3, 112, 112)
            
        Returns:
            Face embeddings of shape (B, embedding_size)
        """
        # Feature extraction
        x = self.conv1(x)           # (B, 64, 56, 56)
        x = self.conv2(x)           # (B, 64, 56, 56)
        x = self.bottlenecks(x)     # (B, 128, H, W) - flexible spatial size
        x = self.conv3(x)           # (B, 512, H, W)
        
        # Global features with adaptive pooling
        x = self.global_pool(x)     # (B, 512, 1, 1) - guaranteed size
        x = self.bn4(x)
        
        # Flatten and get embedding
        x = x.view(x.size(0), -1)   # (B, 512) - always 512 features now
        x = self.dropout(x)
        x = self.linear(x)          # (B, embedding_size)
        x = self.bn5(x)
        
        return x
    
    def get_embedding(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """
        Get normalized face embedding
        
        Args:
            x: Input tensor of shape (B, 3, 112, 112)
            normalize: Whether to L2 normalize the embedding
            
        Returns:
            Face embeddings (optionally normalized)
        """
        embedding = self.forward(x)
        
        if normalize:
            embedding = nn.functional.normalize(embedding, p=2, dim=1)
            
        return embedding
    
    @property
    def num_parameters(self) -> int:
        """Get total number of parameters"""
        return sum(p.numel() for p in self.parameters())
    
    @property
    def num_trainable_parameters(self) -> int:
        """Get number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_mobilefacenet(embedding_size: int = 128, 
                        pretrained: Optional[str] = None,
                        device: str = 'cpu',
                        use_persistent_weights: bool = True) -> MobileFaceNet:
    """
    Create MobileFaceNet model with optional persistent weights
    
    Args:
        embedding_size: Size of face embedding vector
        pretrained: Path to pretrained weights
        device: Device to load model on
        use_persistent_weights: Whether to use persistent model weights
        
    Returns:
        MobileFaceNet model
    """
    model = MobileFaceNet(embedding_size=embedding_size)
    
    # Try to load from persistent weights first
    if use_persistent_weights and not pretrained:
        import os
        persistent_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                     "models", "mobilefacenet_weights.pth")
        
        if os.path.exists(persistent_path):
            try:
                state_dict = torch.load(persistent_path, map_location=device)
                model.load_state_dict(state_dict, strict=False)
                print(f"✓ Loaded persistent weights from: {persistent_path}")
                model.to(device)
                return model
            except Exception as e:
                print(f"⚠️  Failed to load persistent weights: {e}")
    
    # Load from pretrained path
    if pretrained:
        try:
            checkpoint = torch.load(pretrained, map_location=device)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model' in checkpoint:
                    state_dict = checkpoint['model']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
                
            model.load_state_dict(state_dict, strict=False)
            print(f"✓ Loaded pretrained weights from: {pretrained}")
            
        except Exception as e:
            print(f"⚠️  Failed to load pretrained weights: {e}")
            print("Using randomly initialized weights")
    
    # If no weights loaded, use deterministic initialization
    if not pretrained and (not use_persistent_weights or 
                          not os.path.exists(os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                                         "models", "mobilefacenet_weights.pth"))):
        print("⚠️  Using randomly initialized weights - embeddings will be inconsistent!")
        print("   Run 'python model_persistence.py' to create persistent weights")
    
    model.to(device)
    return model


if __name__ == "__main__":
    # Test model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing MobileFaceNet on {device}")
    
    model = create_mobilefacenet(embedding_size=128, device=device)
    model.eval()
    
    # Test input
    batch_size = 2
    x = torch.randn(batch_size, 3, 112, 112).to(device)
    
    print(f"Input shape: {x.shape}")
    print(f"Model parameters: {model.num_parameters:,}")
    print(f"Trainable parameters: {model.num_trainable_parameters:,}")
    
    # Forward pass
    with torch.no_grad():
        embedding = model.get_embedding(x, normalize=True)
        
    print(f"Output embedding shape: {embedding.shape}")
    print(f"Embedding norm: {torch.norm(embedding, dim=1)}")
    
    print("✓ MobileFaceNet test passed!")