#!/usr/bin/env python3
"""
Feature Quality Tester
Test kualitas ekstraksi fitur dengan berbagai metode preprocessing
"""

import sys
import cv2
import numpy as np
import torch
from pathlib import Path

# Add src to path
sys.path.append('src')

from models import create_mobilefacenet
from config import get_config
from torchvision import transforms

class FeatureQualityTester:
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
    
    def test_preprocessing_methods(self, face_img):
        """Test different preprocessing methods"""
        methods = {
            'original': self._preprocess_original,
            'histogram_eq': self._preprocess_histeq,
            'clahe': self._preprocess_clahe,
            'illumination_norm': self._preprocess_illum_norm,
            'enhanced': self._preprocess_enhanced
        }
        
        results = {}
        
        for method_name, method_func in methods.items():
            try:
                processed = method_func(face_img)
                if processed is not None:
                    embedding = self._extract_embedding(processed)
                    quality = self._analyze_embedding_quality(embedding)
                    
                    results[method_name] = {
                        'embedding': embedding,
                        'quality': quality,
                        'processed_image': processed
                    }
                    
            except Exception as e:
                print(f"Error with {method_name}: {e}")
        
        return results
    
    def _preprocess_original(self, face_img):
        """Original preprocessing"""
        if len(face_img.shape) == 3:
            face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        else:
            face_rgb = face_img
        return cv2.resize(face_rgb, (112, 112))
    
    def _preprocess_histeq(self, face_img):
        """Histogram equalization"""
        if len(face_img.shape) == 3:
            face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            face_yuv = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2YUV)
            face_yuv[:,:,0] = cv2.equalizeHist(face_yuv[:,:,0])
            face_rgb = cv2.cvtColor(face_yuv, cv2.COLOR_YUV2RGB)
        else:
            face_rgb = cv2.equalizeHist(face_img)
        return cv2.resize(face_rgb, (112, 112))
    
    def _preprocess_clahe(self, face_img):
        """CLAHE preprocessing"""
        if len(face_img.shape) == 3:
            face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            face_yuv = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2YUV)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            face_yuv[:,:,0] = clahe.apply(face_yuv[:,:,0])
            face_rgb = cv2.cvtColor(face_yuv, cv2.COLOR_YUV2RGB)
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            face_rgb = clahe.apply(face_img)
        return cv2.resize(face_rgb, (112, 112))
    
    def _preprocess_illum_norm(self, face_img):
        """Illumination normalization"""
        if len(face_img.shape) == 3:
            face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            lab = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2LAB)
            
            l_channel = lab[:,:,0].astype(np.float32)
            illumination = cv2.GaussianBlur(l_channel, (0, 0), sigmaX=face_img.shape[0]/4)
            normalized_l = l_channel - illumination + np.mean(illumination)
            normalized_l = np.clip(normalized_l, 0, 255)
            
            lab[:,:,0] = normalized_l.astype(np.uint8)
            face_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            face_rgb = face_img
        
        return cv2.resize(face_rgb, (112, 112))
    
    def _preprocess_enhanced(self, face_img):
        """Enhanced preprocessing (combination)"""
        if len(face_img.shape) == 3:
            face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            
            # CLAHE
            face_yuv = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2YUV)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            face_yuv[:,:,0] = clahe.apply(face_yuv[:,:,0])
            face_enhanced = cv2.cvtColor(face_yuv, cv2.COLOR_YUV2RGB)
            
            # Resize with high quality
            face_resized = cv2.resize(face_enhanced, (112, 112), interpolation=cv2.INTER_LANCZOS4)
            
            # Bilateral filter
            face_final = cv2.bilateralFilter(face_resized, 5, 20, 20)
        else:
            face_final = cv2.resize(face_img, (112, 112))
        
        return face_final
    
    def _extract_embedding(self, processed_face):
        """Extract embedding from processed face"""
        face_tensor = self.transform(processed_face).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            embedding = self.model.get_embedding(face_tensor, normalize=True)
        
        return embedding.cpu().numpy().flatten()
    
    def _analyze_embedding_quality(self, embedding):
        """Analyze embedding quality"""
        return {
            'std': np.std(embedding),
            'norm': np.linalg.norm(embedding),
            'mean': np.mean(embedding),
            'min': np.min(embedding),
            'max': np.max(embedding),
            'unique_ratio': len(np.unique(np.round(embedding, 3))) / len(embedding),
            'zero_ratio': np.sum(np.abs(embedding) < 0.01) / len(embedding)
        }
    
    def compare_methods(self, results):
        """Compare different preprocessing methods"""
        print("\n🔍 PREPROCESSING METHOD COMPARISON")
        print("="*60)
        
        # Score each method
        scores = {}
        
        for method_name, result in results.items():
            quality = result['quality']
            
            # Scoring criteria
            std_score = min(quality['std'] * 10, 1.0)  # Higher std = better features
            norm_score = 1.0 - abs(1.0 - quality['norm'])  # Closer to 1.0 = better
            unique_score = quality['unique_ratio']  # More unique values = better
            zero_penalty = quality['zero_ratio']  # Fewer zeros = better
            
            total_score = (std_score + norm_score + unique_score - zero_penalty) / 3
            scores[method_name] = total_score
            
            print(f"\n📊 {method_name.upper()}:")
            print(f"   Std Dev: {quality['std']:.4f}")
            print(f"   Norm: {quality['norm']:.4f}")
            print(f"   Mean: {quality['mean']:.4f}")
            print(f"   Range: [{quality['min']:.4f}, {quality['max']:.4f}]")
            print(f"   Uniqueness: {quality['unique_ratio']:.3f}")
            print(f"   Zero ratio: {quality['zero_ratio']:.3f}")
            print(f"   Quality Score: {total_score:.3f}")
        
        # Rank methods
        ranked_methods = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        print(f"\n🏆 RANKING:")
        for i, (method, score) in enumerate(ranked_methods):
            print(f"   {i+1}. {method}: {score:.3f}")
        
        return ranked_methods
    
    def test_with_pairs(self):
        """Test with same/different person pairs"""
        known_faces_dir = Path("data/known_faces")
        
        if not known_faces_dir.exists():
            print("No known faces directory found")
            return
        
        people = [p for p in known_faces_dir.iterdir() if p.is_dir()]
        
        if len(people) < 2:
            print("Need at least 2 people for comparison test")
            return
            
        # Test with first two people
        person1_dir = people[0]
        person2_dir = people[1]
        
        # Get first image from each person
        p1_imgs = list(person1_dir.glob("*.jpg")) + list(person1_dir.glob("*.png"))
        p2_imgs = list(person2_dir.glob("*.jpg")) + list(person2_dir.glob("*.png"))
        
        if not p1_imgs or not p2_imgs:
            print("Could not find images for both people")
            return
        
        img1 = cv2.imread(str(p1_imgs[0]))
        img2 = cv2.imread(str(p2_imgs[0]))
        
        print(f"\n👥 TESTING DISCRIMINATION: {person1_dir.name} vs {person2_dir.name}")
        print("="*60)
        
        # Test each preprocessing method
        methods = ['original', 'histogram_eq', 'clahe', 'illumination_norm', 'enhanced']
        
        for method in methods:
            results1 = self.test_preprocessing_methods(img1)
            results2 = self.test_preprocessing_methods(img2)
            
            if method in results1 and method in results2:
                emb1 = results1[method]['embedding']
                emb2 = results2[method]['embedding']
                
                # Calculate similarity
                similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
                
                print(f"\n🔄 {method.upper()}:")
                print(f"   Similarity: {similarity:.4f}")
                print(f"   Distance: {np.linalg.norm(emb1 - emb2):.4f}")
                
                # Quality comparison
                q1 = results1[method]['quality']
                q2 = results2[method]['quality']
                
                print(f"   {person1_dir.name} std: {q1['std']:.4f}")
                print(f"   {person2_dir.name} std: {q2['std']:.4f}")
                print(f"   Std diff: {abs(q1['std'] - q2['std']):.4f}")

def main():
    """Main function"""
    print("🧪 FEATURE QUALITY TESTING TOOL")
    print("="*60)
    
    tester = FeatureQualityTester()
    
    # Test with images from known_faces if available
    known_faces_dir = Path("data/known_faces")
    
    if known_faces_dir.exists():
        # Single image test
        for person_dir in known_faces_dir.iterdir():
            if person_dir.is_dir():
                print(f"\n👤 Testing with {person_dir.name}")
                
                image_files = list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.png"))
                
                if image_files:
                    img_path = image_files[0]
                    img = cv2.imread(str(img_path))
                    
                    if img is not None:
                        results = tester.test_preprocessing_methods(img)
                        ranking = tester.compare_methods(results)
                        
                        print(f"\n💡 RECOMMENDATION: Use '{ranking[0][0]}' preprocessing")
                        break
        
        # Pair discrimination test
        tester.test_with_pairs()
        
    else:
        print("No test images found in data/known_faces")
    
    print(f"\n" + "="*60)
    print("📝 SUMMARY:")
    print("• Higher Std Dev = More discriminative features")
    print("• Norm close to 1.0 = Proper normalization") 
    print("• Higher Uniqueness = Less redundant features")
    print("• Lower Zero ratio = More active features")
    print("• Lower Similarity between different people = Better discrimination")

if __name__ == "__main__":
    main()