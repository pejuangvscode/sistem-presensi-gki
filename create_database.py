import os
import json
import numpy as np
import cv2
import torch
from pathlib import Path
from torchvision import transforms
from tqdm import tqdm

# Import MobileFaceNet dari file utama
# Atau copy class MobileFaceNet dan Bottleneck ke sini

class Bottleneck(torch.nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion):
        super(Bottleneck, self).__init__()
        hidden_dim = in_channels * expansion
        self.use_residual = stride == 1 and in_channels == out_channels
        
        layers = []
        if expansion != 1:
            layers.append(torch.nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False))
            layers.append(torch.nn.BatchNorm2d(hidden_dim))
            layers.append(torch.nn.PReLU(hidden_dim))
        
        layers.extend([
            torch.nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            torch.nn.BatchNorm2d(hidden_dim),
            torch.nn.PReLU(hidden_dim),
            torch.nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            torch.nn.BatchNorm2d(out_channels)
        ])
        
        self.conv = torch.nn.Sequential(*layers)
        
    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)

class MobileFaceNet(torch.nn.Module):
    def __init__(self, embedding_size=128):
        super(MobileFaceNet, self).__init__()
        
        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv2d(3, 64, 3, 2, 1, bias=False),
            torch.nn.BatchNorm2d(64),
            torch.nn.PReLU(64)
        )
        
        self.conv2 = torch.nn.Sequential(
            torch.nn.Conv2d(64, 64, 3, 1, 1, groups=64, bias=False),
            torch.nn.BatchNorm2d(64),
            torch.nn.PReLU(64)
        )
        
        self.bottlenecks = torch.nn.Sequential(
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
        
        self.conv3 = torch.nn.Sequential(
            torch.nn.Conv2d(128, 512, 1, 1, 0, bias=False),
            torch.nn.BatchNorm2d(512),
            torch.nn.PReLU(512)
        )
        
        self.conv4 = torch.nn.Conv2d(512, 512, (7, 7), 1, 0, groups=512, bias=False)
        self.bn4 = torch.nn.BatchNorm2d(512)
        
        self.linear = torch.nn.Linear(512, embedding_size, bias=False)
        self.bn5 = torch.nn.BatchNorm1d(embedding_size)
        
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

def create_face_database(data_dir, model_path, output_db='face_database.npy', 
                         output_metadata='face_metadata.json'):
    """
    Membuat database wajah dari folder yang berisi subfolder untuk setiap orang.
    
    Struktur folder yang diharapkan:
    data_dir/
        ├── Nama_Orang_1/
        │   ├── foto1.jpg
        │   ├── foto2.jpg
        │   └── ...
        ├── Nama_Orang_2/
        │   ├── foto1.jpg
        │   └── ...
        └── ...
    """
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = MobileFaceNet(embedding_size=128)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Model loaded from {model_path}")
    else:
        print(f"Warning: Model not found at {model_path}")
        print("Using untrained model. Results may not be accurate.")
    
    model.to(device)
    model.eval()
    
    # Transform
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Face detector
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    embeddings = []
    metadata = []
    
    # Get all person directories
    person_dirs = [d for d in Path(data_dir).iterdir() if d.is_dir()]
    
    print(f"\nFound {len(person_dirs)} people in database")
    print("Processing faces...\n")
    
    for person_dir in tqdm(person_dirs, desc="Processing people"):
        person_name = person_dir.name
        image_files = list(person_dir.glob('*.jpg')) + list(person_dir.glob('*.png')) + \
                     list(person_dir.glob('*.jpeg'))
        
        person_embeddings = []
        
        for img_path in image_files:
            # Read image
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            # Detect face
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
            
            if len(faces) == 0:
                print(f"Warning: No face detected in {img_path}")
                continue
            
            # Use largest face
            if len(faces) > 1:
                faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
            
            x, y, w, h = faces[0]
            face_img = img[y:y+h, x:x+w]
            
            # Extract embedding
            face_tensor = transform(face_img).unsqueeze(0).to(device)
            with torch.no_grad():
                embedding = model(face_tensor)
            
            person_embeddings.append(embedding.cpu().numpy().flatten())
        
        if len(person_embeddings) > 0:
            # Average embeddings for this person
            avg_embedding = np.mean(person_embeddings, axis=0)
            
            embeddings.append(avg_embedding)
            metadata.append({
                'name': person_name,
                'num_images': len(person_embeddings),
                'id': len(metadata)
            })
            
            print(f"✓ {person_name}: {len(person_embeddings)} images processed")
        else:
            print(f"✗ {person_name}: No valid faces found")
    
    # Save database
    embeddings_array = np.array(embeddings)
    np.save(output_db, embeddings_array)
    
    with open(output_metadata, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n{'='*50}")
    print(f"Database created successfully!")
    print(f"Total people: {len(metadata)}")
    print(f"Database saved to: {output_db}")
    print(f"Metadata saved to: {output_metadata}")
    print(f"{'='*50}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Create face database for attendance system')
    parser.add_argument('--data_dir', type=str, default='face_data',
                       help='Directory containing face images organized by person')
    parser.add_argument('--model_path', type=str, default='mobilefacenet.pth',
                       help='Path to trained MobileFaceNet model')
    parser.add_argument('--output_db', type=str, default='face_database.npy',
                       help='Output path for face database')
    parser.add_argument('--output_metadata', type=str, default='face_metadata.json',
                       help='Output path for metadata')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory '{args.data_dir}' not found")
        print("\nPlease create a directory structure like:")
        print("face_data/")
        print("  ├── John_Doe/")
        print("  │   ├── photo1.jpg")
        print("  │   └── photo2.jpg")
        print("  └── Jane_Smith/")
        print("      └── photo1.jpg")
        exit(1)
    
    create_face_database(args.data_dir, args.model_path, args.output_db, args.output_metadata)