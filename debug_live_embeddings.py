#!/usr/bin/env python3
"""
Debug similarity antara stored vs live embeddings
"""

import sys
import cv2
import numpy as np
import torch
from pathlib import Path
import sqlite3

# Add src to path
sys.path.append('src')

from models import create_mobilefacenet
from config import get_config
from torchvision import transforms
from database import get_db_connection

class EmbeddingDebugger:
    def __init__(self):
        self.config = get_config()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = create_mobilefacenet(use_persistent_weights=True)
        self.model.eval()
        
        # Transforms
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def _preprocess_face_advanced(self, face_img):
        """Advanced face preprocessing (same as main.py)"""
        try:
            if face_img.size == 0:
                return None
            
            # Ensure minimum face size
            if face_img.shape[0] < 40 or face_img.shape[1] < 40:
                return None
            
            # Convert to RGB if needed
            if len(face_img.shape) == 3 and face_img.shape[2] == 3:
                face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            else:
                face_rgb = face_img
            
            # Multi-step enhancement for better feature extraction
            
            # Step 1: CLAHE for adaptive contrast enhancement
            if len(face_rgb.shape) == 3:
                face_yuv = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2YUV)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                face_yuv[:,:,0] = clahe.apply(face_yuv[:,:,0])
                face_enhanced = cv2.cvtColor(face_yuv, cv2.COLOR_YUV2RGB)
            else:
                face_enhanced = face_rgb
            
            # Step 2: Resize with high-quality interpolation
            face_resized = cv2.resize(face_enhanced, (112, 112), interpolation=cv2.INTER_LANCZOS4)
            
            # Step 3: Gentle denoising while preserving features
            face_denoised = cv2.bilateralFilter(face_resized, 5, 20, 20)
            
            # Step 4: Normalize illumination
            face_normalized = self._normalize_illumination(face_denoised)
            
            # Ensure proper data type and range
            face_final = np.clip(face_normalized, 0, 255).astype(np.uint8)
            
            return face_final
            
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return None
    
    def _normalize_illumination(self, face_img):
        """Normalize illumination to reduce lighting variations"""
        try:
            if len(face_img.shape) == 3:
                # Convert to LAB color space for better illumination handling
                lab = cv2.cvtColor(face_img, cv2.COLOR_RGB2LAB)
                
                # Apply illumination normalization to L channel
                l_channel = lab[:,:,0].astype(np.float32)
                
                # Gaussian blur to estimate illumination
                illumination = cv2.GaussianBlur(l_channel, (0, 0), sigmaX=face_img.shape[0]/4)
                
                # Normalize
                normalized_l = l_channel - illumination + np.mean(illumination)
                
                # Clip to valid range
                normalized_l = np.clip(normalized_l, 0, 255)
                
                # Replace L channel
                lab[:,:,0] = normalized_l.astype(np.uint8)
                
                # Convert back to RGB
                normalized_face = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
                
                return normalized_face
            else:
                return face_img
                
        except Exception as e:
            print(f"Illumination normalization failed: {e}")
            return face_img
    
    def _extract_embedding(self, processed_face):
        """Extract embedding from processed face"""
        face_tensor = self.transform(processed_face).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            embedding = self.model.get_embedding(face_tensor, normalize=True)
        
        return embedding.cpu().numpy().flatten()
    
    def get_stored_embeddings(self):
        """Get embeddings from database"""
        embeddings = []
        
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT face_embeddings.embedding, people.name 
                FROM face_embeddings 
                JOIN people ON face_embeddings.person_id = people.id
                WHERE people.is_active = 1
            """)
            
            for row in cursor.fetchall():
                embedding_blob = row[0]
                name = row[1]
                
                # Deserialize embedding
                embedding = np.frombuffer(embedding_blob, dtype=np.float32)
                embeddings.append((embedding, name))
        
        return embeddings
    
    def debug_live_vs_stored(self):
        """Debug similarity between live capture and stored embeddings"""
        print("🔍 DEBUGGING LIVE vs STORED EMBEDDINGS")
        print("="*60)
        
        # Get stored embeddings
        stored_embeddings = self.get_stored_embeddings()
        print(f"📊 Found {len(stored_embeddings)} stored embeddings")
        
        if not stored_embeddings:
            print("❌ No stored embeddings found!")
            return
        
        # Test with latest unknown face
        unknown_dir = Path("data/unknown_faces")
        if not unknown_dir.exists():
            print("❌ No unknown faces directory!")
            return
        
        # Get latest unknown face
        unknown_folders = sorted([d for d in unknown_dir.iterdir() if d.is_dir()])
        if not unknown_folders:
            print("❌ No unknown face folders!")
            return
        
        latest_folder = unknown_folders[-1]
        print(f"🎯 Testing with: {latest_folder.name}")
        
        # Process some images from unknown folder
        image_files = list(latest_folder.glob("*.jpg"))[:5]  # Test first 5
        
        print(f"\\n🔍 PROCESSING {len(image_files)} LIVE IMAGES:")
        
        for i, img_path in enumerate(image_files):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            # Process with same preprocessing as main.py
            processed = self._preprocess_face_advanced(img)
            if processed is None:
                continue
            
            live_embedding = self._extract_embedding(processed)
            
            print(f"\\n📸 Image {i+1}: {img_path.name}")
            
            # Compare with all stored embeddings
            for j, (stored_emb, name) in enumerate(stored_embeddings):
                similarity = np.dot(live_embedding, stored_emb)
                print(f"   vs {name} #{j+1}: {similarity:.4f}")
        
        # Sample analysis
        print(f"\\n📊 STORED EMBEDDINGS ANALYSIS:")
        for i, (emb1, name1) in enumerate(stored_embeddings[:3]):
            for j, (emb2, name2) in enumerate(stored_embeddings[:3]):
                if i != j:
                    similarity = np.dot(emb1, emb2)
                    print(f"   {name1} vs {name2}: {similarity:.4f}")

def main():
    debugger = EmbeddingDebugger()
    debugger.debug_live_vs_stored()

if __name__ == "__main__":
    main()