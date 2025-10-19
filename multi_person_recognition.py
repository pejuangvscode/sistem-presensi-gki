#!/usr/bin/env python3
"""
Enhanced Multi-Face Recognition System
Improved handling for multiple faces in frame
"""

import cv2
import numpy as np
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import get_config
from src.database import AttendanceDatabase
from src.models import create_mobilefacenet
from src.face_detection import FaceDetectorFactory
from torchvision import transforms
import torch


class MultiPersonRecognizer:
    """Enhanced recognition for multiple faces"""
    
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
        self.face_detector = FaceDetectorFactory.create_detector('haar', min_face_size=40)
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # Load database embeddings
        self.embeddings_matrix, self.person_ids = self.db.get_all_embeddings_matrix()
        
        print(f"✅ Multi-person recognizer initialized with {len(self.embeddings_matrix)} embeddings")
    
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
    
    def recognize_face(self, face_img, min_confidence=0.13):
        """Recognize single face with confidence"""
        if len(self.embeddings_matrix) == 0:
            return None, 0.0
        
        # Extract embedding
        embedding = self.extract_embedding(face_img)
        if len(embedding) == 0:
            return None, 0.0
        
        # Calculate similarities
        similarities = np.dot(self.embeddings_matrix, embedding)
        max_similarity = np.max(similarities)
        best_match_idx = np.argmax(similarities)
        
        if max_similarity >= min_confidence:
            person_id = self.person_ids[best_match_idx]
            person_info = self.db.get_person_by_id(person_id)
            return person_info, max_similarity
        
        return None, max_similarity
    
    def process_multiple_faces(self, frame):
        """Process all faces in frame and return results"""
        # Detect all faces
        faces = self.face_detector.detect(frame)
        
        if len(faces) == 0:
            return []
        
        results = []
        
        for i, (x, y, w, h) in enumerate(faces):
            # Extract face
            face_img = frame[y:y+h, x:x+w]
            
            # Recognize face
            person_info, confidence = self.recognize_face(face_img)
            
            result = {
                'face_index': i,
                'bbox': (x, y, w, h),
                'face_size': (w, h),
                'person_info': person_info,
                'confidence': confidence,
                'recognized': person_info is not None
            }
            
            results.append(result)
        
        return results
    
    def live_demo(self):
        """Live camera demo with multi-face support"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        print("🎥 Multi-Person Recognition Demo")
        print("📋 Controls:")
        print("   Q - Quit")
        print("   SPACE - Process all faces in current frame")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process faces continuously but only display
            results = self.process_multiple_faces(frame)
            
            # Draw results on frame
            for result in results:
                x, y, w, h = result['bbox']
                
                if result['recognized']:
                    # Green box for recognized faces
                    color = (0, 255, 0)
                    name = result['person_info']['name']
                    confidence = result['confidence']
                    label = f"{name} ({confidence:.3f})"
                else:
                    # Red box for unknown faces
                    color = (0, 0, 255)
                    confidence = result['confidence']
                    label = f"Unknown ({confidence:.3f})"
                
                # Draw bounding box
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                
                # Draw label with background
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                cv2.rectangle(frame, (x, y-25), (x+label_size[0]+10, y), color, -1)
                cv2.putText(frame, label, (x+5, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame info
            info_text = f"Faces: {len(results)} | Threshold: {self.config.recognition_threshold}"
            cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
            
            cv2.imshow('Multi-Person Face Recognition', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                # Detailed analysis of current frame
                if len(results) > 0:
                    print("\n" + "="*60)
                    print("🔍 DETAILED ANALYSIS")
                    print("="*60)
                    
                    for i, result in enumerate(results):
                        print(f"\nFace #{i+1}:")
                        print(f"  Size: {result['face_size'][0]}x{result['face_size'][1]}")
                        print(f"  Confidence: {result['confidence']:.4f}")
                        if result['recognized']:
                            print(f"  ✅ RECOGNIZED: {result['person_info']['name']}")
                        else:
                            print(f"  ❌ UNKNOWN")
                    
                    print("="*60)
                else:
                    print("⚠️  No faces detected in frame")
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    """Main function"""
    print("🎯 ENHANCED MULTI-PERSON FACE RECOGNITION")
    print("="*50)
    
    try:
        recognizer = MultiPersonRecognizer()
        recognizer.live_demo()
    
    except KeyboardInterrupt:
        print("\n👋 Demo ended")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()