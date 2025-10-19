#!/usr/bin/env python3
"""
Threshold Analysis Tool
Analyze similarity distribution to find optimal threshold
"""

import numpy as np
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import get_config
from src.database import AttendanceDatabase
from src.models import create_mobilefacenet
from torchvision import transforms
import torch
import cv2
from src.face_detection import FaceDetectorFactory


class ThresholdAnalyzer:
    """Analyze similarity distribution for optimal threshold"""
    
    def __init__(self):
        self.config = get_config()
        self.db = AttendanceDatabase(self.config.database_path)
        
        # Device setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = create_mobilefacenet(
            embedding_size=self.config.embedding_size,
            pretrained=self.config.model_path,
            device=str(self.device)
        )
        self.model.eval()
        
        # Face detector
        self.face_detector = FaceDetectorFactory.create_detector('haar', min_face_size=20)
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # Load database embeddings
        self.embeddings_matrix, self.person_ids = self.db.get_all_embeddings_matrix()
        
        print(f"✅ Analyzer initialized with {len(self.embeddings_matrix)} embeddings")
    
    def extract_embedding(self, face_img):
        """Extract face embedding"""
        try:
            face_tensor = self.transform(face_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.model.get_embedding(face_tensor, normalize=True)
            
            return embedding.cpu().numpy().flatten()
        except Exception as e:
            print(f"❌ Error extracting embedding: {e}")
            return np.array([])
    
    def analyze_intra_person_similarities(self):
        """Analyze similarities within same person"""
        print("\n📊 INTRA-PERSON SIMILARITY ANALYSIS")
        print("="*50)
        
        # Group embeddings by person
        person_groups = {}
        for i, person_id in enumerate(self.person_ids):
            if person_id not in person_groups:
                person_groups[person_id] = []
            person_groups[person_id].append(self.embeddings_matrix[i])
        
        all_intra_similarities = []
        
        for person_id, embeddings in person_groups.items():
            person_info = self.db.get_person_by_id(person_id)
            person_name = person_info['name']
            
            if len(embeddings) < 2:
                print(f"{person_name}: Only 1 embedding, skipping")
                continue
            
            # Calculate all pairwise similarities within person
            similarities = []
            for i in range(len(embeddings)):
                for j in range(i+1, len(embeddings)):
                    sim = np.dot(embeddings[i], embeddings[j])
                    similarities.append(sim)
            
            min_sim = np.min(similarities)
            max_sim = np.max(similarities)
            avg_sim = np.mean(similarities)
            std_sim = np.std(similarities)
            
            print(f"{person_name}: {len(embeddings)} embeddings")
            print(f"  Min: {min_sim:.4f}, Max: {max_sim:.4f}")
            print(f"  Avg: {avg_sim:.4f}, Std: {std_sim:.4f}")
            
            all_intra_similarities.extend(similarities)
        
        if len(all_intra_similarities) > 0:
            overall_min = np.min(all_intra_similarities)
            overall_max = np.max(all_intra_similarities)
            overall_avg = np.mean(all_intra_similarities)
            overall_std = np.std(all_intra_similarities)
            
            print(f"\nOverall Intra-Person Stats:")
            print(f"  Min: {overall_min:.4f}, Max: {overall_max:.4f}")
            print(f"  Avg: {overall_avg:.4f}, Std: {overall_std:.4f}")
            
            return overall_min, overall_avg, overall_std
        
        return 0, 0, 0
    
    def analyze_inter_person_similarities(self):
        """Analyze similarities between different people"""
        print("\n📊 INTER-PERSON SIMILARITY ANALYSIS")
        print("="*50)
        
        # Group embeddings by person
        person_groups = {}
        for i, person_id in enumerate(self.person_ids):
            if person_id not in person_groups:
                person_groups[person_id] = []
            person_groups[person_id].append(self.embeddings_matrix[i])
        
        all_inter_similarities = []
        person_list = list(person_groups.keys())
        
        for i in range(len(person_list)):
            for j in range(i+1, len(person_list)):
                person1_id = person_list[i]
                person2_id = person_list[j]
                
                person1_name = self.db.get_person_by_id(person1_id)['name']
                person2_name = self.db.get_person_by_id(person2_id)['name']
                
                embeddings1 = person_groups[person1_id]
                embeddings2 = person_groups[person2_id]
                
                # Calculate similarities between all pairs
                similarities = []
                for emb1 in embeddings1:
                    for emb2 in embeddings2:
                        sim = np.dot(emb1, emb2)
                        similarities.append(sim)
                
                if len(similarities) > 0:
                    max_inter_sim = np.max(similarities)
                    avg_inter_sim = np.mean(similarities)
                    
                    print(f"{person1_name} vs {person2_name}:")
                    print(f"  Max: {max_inter_sim:.4f}, Avg: {avg_inter_sim:.4f}")
                    
                    all_inter_similarities.extend(similarities)
        
        if len(all_inter_similarities) > 0:
            overall_max = np.max(all_inter_similarities)
            overall_avg = np.mean(all_inter_similarities)
            overall_std = np.std(all_inter_similarities)
            
            print(f"\nOverall Inter-Person Stats:")
            print(f"  Max: {overall_max:.4f}")
            print(f"  Avg: {overall_avg:.4f}, Std: {overall_std:.4f}")
            
            return overall_max, overall_avg, overall_std
        
        return 0, 0, 0
    
    def test_unknown_faces(self):
        """Test with collected unknown faces"""
        print("\n📊 UNKNOWN FACES SIMILARITY ANALYSIS")
        print("="*50)
        
        unknown_dirs = list(Path("data/unknown_faces").glob("unknown_*"))
        
        if not unknown_dirs:
            print("❌ No unknown faces found")
            return []
        
        unknown_similarities = []
        
        for unknown_dir in unknown_dirs[:5]:  # Test first 5
            image_files = list(unknown_dir.glob("*.jpg"))
            if not image_files:
                continue
            
            # Test first image
            img_path = image_files[0]
            img = cv2.imread(str(img_path))
            
            if img is None:
                continue
            
            # Detect face
            faces = self.face_detector.detect(img)
            if len(faces) == 0:
                continue
            
            # Extract embedding
            x, y, w, h = faces[0]
            face_img = img[y:y+h, x:x+w]
            
            embedding = self.extract_embedding(face_img)
            if len(embedding) == 0:
                continue
            
            # Calculate similarities with all known faces
            similarities = np.dot(self.embeddings_matrix, embedding)
            max_sim = np.max(similarities)
            
            print(f"Unknown face {unknown_dir.name}: Max similarity = {max_sim:.4f}")
            unknown_similarities.append(max_sim)
        
        if len(unknown_similarities) > 0:
            max_unknown = np.max(unknown_similarities)
            avg_unknown = np.mean(unknown_similarities)
            
            print(f"\nUnknown Faces Stats:")
            print(f"  Max: {max_unknown:.4f}")
            print(f"  Avg: {avg_unknown:.4f}")
            
            return unknown_similarities
        
        return []
    
    def recommend_threshold(self, intra_min, inter_max, unknown_max):
        """Recommend optimal threshold"""
        print("\n🎯 THRESHOLD RECOMMENDATION")
        print("="*50)
        
        print(f"Intra-person minimum similarity: {intra_min:.4f}")
        print(f"Inter-person maximum similarity: {inter_max:.4f}")
        print(f"Unknown faces maximum similarity: {unknown_max:.4f}")
        
        # Safe threshold should be above unknown faces but below intra-person
        # Add safety margin
        safety_margin = 0.01
        
        if intra_min > inter_max and intra_min > unknown_max:
            # Good separation
            recommended = max(inter_max, unknown_max) + safety_margin
            
            if recommended < intra_min:
                print(f"✅ Good separation found!")
                print(f"Recommended threshold: {recommended:.4f}")
                print(f"  - Above unknown/inter-person: {max(inter_max, unknown_max):.4f}")
                print(f"  - Below intra-person minimum: {intra_min:.4f}")
            else:
                recommended = (intra_min + max(inter_max, unknown_max)) / 2
                print(f"⚠️  Overlap detected, using middle ground")
                print(f"Recommended threshold: {recommended:.4f}")
        else:
            # Poor separation, use conservative approach
            recommended = intra_min - safety_margin
            print(f"⚠️  Poor separation, using conservative threshold")
            print(f"Recommended threshold: {recommended:.4f}")
        
        return recommended


def main():
    """Main analysis function"""
    print("🔍 FACE RECOGNITION THRESHOLD ANALYSIS")
    print("="*60)
    
    analyzer = ThresholdAnalyzer()
    
    # Analyze intra-person similarities
    intra_min, intra_avg, intra_std = analyzer.analyze_intra_person_similarities()
    
    # Analyze inter-person similarities
    inter_max, inter_avg, inter_std = analyzer.analyze_inter_person_similarities()
    
    # Test unknown faces
    unknown_similarities = analyzer.test_unknown_faces()
    unknown_max = np.max(unknown_similarities) if len(unknown_similarities) > 0 else 0
    
    # Recommend threshold
    recommended = analyzer.recommend_threshold(intra_min, inter_max, unknown_max)
    
    print(f"\n📋 SUMMARY")
    print("="*30)
    print(f"Current threshold: {analyzer.config.recognition_threshold}")
    print(f"Recommended threshold: {recommended:.4f}")
    
    if abs(recommended - analyzer.config.recognition_threshold) > 0.01:
        print(f"⚠️  Consider updating threshold in config.yaml")
    else:
        print(f"✅ Current threshold is acceptable")


if __name__ == "__main__":
    main()