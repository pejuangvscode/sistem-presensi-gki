"""
Script Training MobileFaceNet untuk Face Recognition
Ini adalah script referensi untuk training model dari scratch atau fine-tuning.

CATATAN: Training membutuhkan dataset besar (ribuan gambar dari ratusan orang)
Untuk GKI Karawaci, Anda bisa:
1. Gunakan pre-trained model
2. Fine-tune dengan data jemaat
3. Train dari scratch (butuh dataset besar)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import os

# Import MobileFaceNet architecture
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion):
        super(Bottleneck, self).__init__()
        hidden_dim = in_channels * expansion
        self.use_residual = stride == 1 and in_channels == out_channels
        
        layers = []
        if expansion != 1:
            layers.append(nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.PReLU(hidden_dim))
        
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.PReLU(hidden_dim),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
        
        self.conv = nn.Sequential(*layers)
        
    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)

class MobileFaceNet(nn.Module):
    def __init__(self, embedding_size=128):
        super(MobileFaceNet, self).__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 64, 3, 1, 1, groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64)
        )
        
        self.bottlenecks = nn.Sequential(
            Bottleneck(64, 64, 2, 2),
            Bottleneck(64, 64, 1, 2),
            Bottleneck(64, 64, 1, 2),
            Bottleneck(64, 64, 1, 2),
            Bottleneck(64, 64, 1, 2),
            
            Bottleneck(64, 128, 2, 4),
            Bottleneck(128, 128, 1, 2),
            Bottleneck(128, 128, 1, 2),
            Bottleneck(128, 128, 1, 2),
            Bottleneck(128, 128, 1, 2),
            Bottleneck(128, 128, 1, 2),
            
            Bottleneck(128, 128, 1, 4),
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 512, 1, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.PReLU(512)
        )
        
        self.conv4 = nn.Conv2d(512, 512, (7, 7), 1, 0, groups=512, bias=False)
        self.bn4 = nn.BatchNorm2d(512)
        
        self.linear = nn.Linear(512, embedding_size, bias=False)
        self.bn5 = nn.BatchNorm1d(embedding_size)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.bottlenecks(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.bn4(x)
        x = x.view(x.size(0), -1)
        x = self.linear(x)
        x = self.bn5(x)
        return x

# ArcFace Loss for face recognition
class ArcFaceLoss(nn.Module):
    def __init__(self, embedding_size, num_classes, s=30.0, m=0.50):
        super(ArcFaceLoss, self).__init__()
        self.embedding_size = embedding_size
        self.num_classes = num_classes
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)
        
    def forward(self, embeddings, labels):
        # Normalize features and weights
        embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
        weight = nn.functional.normalize(self.weight, p=2, dim=1)
        
        # Cosine similarity
        cosine = nn.functional.linear(embeddings, weight)
        
        # Add margin
        theta = torch.acos(torch.clamp(cosine, -1.0 + 1e-7, 1.0 - 1e-7))
        target_logits = torch.cos(theta + self.m)
        
        # One-hot encoding
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)
        
        # Combine
        output = (one_hot * target_logits) + ((1.0 - one_hot) * cosine)
        output *= self.s
        
        return output

# Dataset class
class FaceDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}
        
        # Load data
        for idx, person_dir in enumerate(sorted(self.data_dir.iterdir())):
            if not person_dir.is_dir():
                continue
            
            self.class_to_idx[person_dir.name] = idx
            
            for img_path in person_dir.glob('*.jpg'):
                self.samples.append((str(img_path), idx))
            for img_path in person_dir.glob('*.png'):
                self.samples.append((str(img_path), idx))
        
        print(f"Loaded {len(self.samples)} images from {len(self.class_to_idx)} people")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Detect face
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
        
        if len(faces) > 0:
            # Use largest face
            faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
            x, y, w, h = faces[0]
            img = img[y:y+h, x:x+w]
        
        if self.transform:
            img = self.transform(img)
        
        return img, label

def train_model(data_dir, output_path='mobilefacenet.pth', num_epochs=50, 
                batch_size=32, learning_rate=0.001, embedding_size=128):
    """
    Train MobileFaceNet model
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")
    
    # Data transforms
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((112, 112)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Dataset and dataloader
    dataset = FaceDataset(data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, 
                           num_workers=4, pin_memory=True)
    
    num_classes = len(dataset.class_to_idx)
    print(f"Number of classes: {num_classes}")
    
    # Model
    model = MobileFaceNet(embedding_size=embedding_size)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = ArcFaceLoss(embedding_size, num_classes, s=30.0, m=0.50)
    criterion = criterion.to(device)
    
    optimizer = optim.Adam([
        {'params': model.parameters()},
        {'params': criterion.parameters()}
    ], lr=learning_rate)
    
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    # Training loop
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{num_epochs}')
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward
            embeddings = model(images)
            logits = criterion(embeddings, labels)
            loss = nn.functional.cross_entropy(logits, labels)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        epoch_loss = running_loss / len(dataloader)
        print(f'Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}')
        
        # Save best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), output_path)
            print(f'Model saved to {output_path}')
        
        scheduler.step()
    
    print('Training completed!')
    return model

# Fine-tuning function
def finetune_model(pretrained_path, data_dir, output_path='mobilefacenet_finetuned.pth',
                   num_epochs=20, batch_size=16, learning_rate=0.0001):
    """
    Fine-tune pre-trained model with new data
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load pre-trained model
    model = MobileFaceNet(embedding_size=128)
    model.load_state_dict(torch.load(pretrained_path, map_location=device))
    model = model.to(device)
    
    print("Pre-trained model loaded successfully")
    
    # Freeze early layers
    for name, param in model.named_parameters():
        if 'conv1' in name or 'conv2' in name:
            param.requires_grad = False
    
    # Continue with training process
    return train_model(data_dir, output_path, num_epochs, batch_size, learning_rate)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train MobileFaceNet for face recognition')
    parser.add_argument('--mode', type=str, choices=['train', 'finetune'], required=True,
                       help='Training mode: train from scratch or finetune')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing training data')
    parser.add_argument('--pretrained', type=str, default=None,
                       help='Path to pre-trained model (for finetuning)')
    parser.add_argument('--output', type=str, default='mobilefacenet.pth',
                       help='Output path for trained model')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory '{args.data_dir}' not found")
        exit(1)
    
    if args.mode == 'train':
        print("Training from scratch...")
        train_model(args.data_dir, args.output, args.epochs, args.batch_size, args.lr)
    elif args.mode == 'finetune':
        if args.pretrained is None or not os.path.exists(args.pretrained):
            print("Error: Pre-trained model path required for finetuning")
            exit(1)
        print("Fine-tuning pre-trained model...")
        finetune_model(args.pretrained, args.data_dir, args.output, 
                      args.epochs, args.batch_size, args.lr)