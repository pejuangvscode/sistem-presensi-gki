#!/usr/bin/env python3
"""
Enhanced Face Recognition Module
Supports both cosine similarity and Euclidean distance for random weights
"""

import numpy as np
from typing import Optional, Tuple, Dict, Any
import torch
from pathlib import Path
import sys

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.database import AttendanceDatabase
from src.models import create_mobilefacenet
from torchvision import transforms


class EnhancedFaceRecognizer:
    """Enhanced face recognition with multiple similarity metrics"""
    
    def __init__(self, config):
        self.config = config
        self.db = AttendanceDatabase(config.database_path)
        
        # Device setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = create_mobilefacenet(
            embedding_size=config.embedding_size,
            pretrained=config.model_path,
            device=str(self.device)
        )
        self.model.eval()
        
        # Check if we're using pretrained weights
        self.is_pretrained = Path(config.model_path).exists() and Path(config.model_path).stat().st_size > 1000
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        print(f"🔧 Face recognizer initialized (pretrained: {self.is_pretrained})")
    
    def extract_embedding(self, face_img: np.ndarray) -> np.ndarray:
        """Extract face embedding from image"""
        try:
            face_tensor = self.transform(face_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.model.get_embedding(face_tensor, normalize=True)
            
            return embedding.cpu().numpy().flatten()
        except Exception as e:
            print(f"❌ Error extracting embedding: {e}")
            return np.array([])
    
    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Calculate cosine similarity"""
        return np.dot(emb1, emb2)  # Already normalized embeddings
    
    def euclidean_distance(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Calculate Euclidean distance"""
        return np.linalg.norm(emb1 - emb2)
    
    def recognize_face_enhanced(self, face_img: np.ndarray) -> Tuple[Optional[Dict[str, Any]], float, Dict[str, Any]]:
        """Enhanced face recognition with multiple metrics"""
        
        # Get all embeddings from database
        embeddings_matrix, person_ids = self.db.get_all_embeddings_matrix()
        
        if len(embeddings_matrix) == 0:
            return None, 0.0, {'error': 'No face embeddings in database'}
        
        # Extract embedding for test face
        test_embedding = self.extract_embedding(face_img)
        if len(test_embedding) == 0:
            return None, 0.0, {'error': 'Failed to extract embedding'}
        
        # Calculate both metrics
        cosine_similarities = np.array([
            self.cosine_similarity(test_embedding, db_emb) 
            for db_emb in embeddings_matrix
        ])
        
        euclidean_distances = np.array([
            self.euclidean_distance(test_embedding, db_emb)
            for db_emb in embeddings_matrix
        ])
        
        # Convert Euclidean distances to similarities (inverse relationship)
        # Use sigmoid-like function to map distances to [0, 1]
        euclidean_similarities = 1.0 / (1.0 + euclidean_distances)
        
        # Decide which metric to use
        max_cosine = np.max(cosine_similarities)
        max_euclidean = np.max(euclidean_similarities)
        
        debug_info = {
            'max_cosine_similarity': max_cosine,
            'max_euclidean_similarity': max_euclidean,
            'is_pretrained': self.is_pretrained,
            'cosine_similarities': cosine_similarities,
            'euclidean_distances': euclidean_distances,
            'euclidean_similarities': euclidean_similarities
        }
        
        # Choose best metric based on model type and results
        if not self.is_pretrained:
            # For random weights, Euclidean might work better
            if max_euclidean > max_cosine or max_cosine < 0.5:
                similarities = euclidean_similarities
                max_similarity = max_euclidean
                threshold = 0.85  # Based on intra-person euclidean similarities (0.9047-0.9952)
                metric_used = 'euclidean'
            else:
                similarities = cosine_similarities
                max_similarity = max_cosine
                threshold = 0.99  # Based on intra-person cosine similarities (0.9945-1.0000)
                metric_used = 'cosine'
        else:
            # For pretrained model, use cosine similarity
            similarities = cosine_similarities
            max_similarity = max_cosine
            threshold = self.config.recognition_threshold
            metric_used = 'cosine'
        
        debug_info['metric_used'] = metric_used
        debug_info['threshold'] = threshold
        debug_info['max_similarity'] = max_similarity
        
        # Find best match
        best_match_idx = np.argmax(similarities)
        
        if max_similarity >= threshold:
            person_id = person_ids[best_match_idx]
            person_info = self.db.get_person_by_id(person_id)
            return person_info, max_similarity, debug_info
        
        return None, max_similarity, debug_info


def main():
    """Test the enhanced face recognizer"""
    from src.config import get_config
    import cv2
    
    config = get_config()
    recognizer = EnhancedFaceRecognizer(config)
    
    print("🎥 Testing enhanced face recognition with camera...")
    print("Press SPACE to test recognition, Q to quit")
    
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        cv2.imshow('Enhanced Face Recognition Test', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord(' '):
            # Detect face first, then test recognition
            from src.face_detection import FaceDetectorFactory
            
            face_detector = FaceDetectorFactory.create_detector('haar', min_face_size=20)
            faces = face_detector.detect(frame)
            
            if len(faces) == 0:
                print("⚠️  No faces detected in frame")
                continue
            
            # Use first detected face
            x, y, w, h = faces[0]
            face_img = frame[y:y+h, x:x+w]
            
            person_info, confidence, debug_info = recognizer.recognize_face_enhanced(face_img)
            
            print("\n" + "="*60)
            print("🔍 ENHANCED RECOGNITION RESULTS")
            print("="*60)
            print(f"Metric used: {debug_info['metric_used']}")
            print(f"Threshold: {debug_info['threshold']}")
            print(f"Max cosine similarity: {debug_info['max_cosine_similarity']:.4f}")
            print(f"Max euclidean similarity: {debug_info['max_euclidean_similarity']:.4f}")
            print(f"Final similarity: {debug_info['max_similarity']:.4f}")
            
            if person_info:
                print(f"✅ RECOGNIZED: {person_info['name']} (confidence: {confidence:.4f})")
            else:
                print("❌ NOT RECOGNIZED")
            
            print("="*60)
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()