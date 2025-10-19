#!/usr/bin/env python3
"""
Debug Face Recognition Tool
Tool untuk debug dan test face recognition sistem presensi
"""

import cv2
import numpy as np
import torch
import sys
from pathlib import Path
from torchvision import transforms

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import get_config
from src.database import AttendanceDatabase
from src.models import create_mobilefacenet
from src.face_detection import FaceDetectorFactory


class FaceRecognitionDebugger:
    """Debug tool for face recognition"""
    
    def __init__(self):
        self.config = get_config()
        self.db = AttendanceDatabase(self.config.database_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load face model
        self.face_model = create_mobilefacenet(
            embedding_size=self.config.embedding_size,
            pretrained=self.config.model_path,
            device=str(self.device)
        )
        self.face_model.eval()
        
        # Load face detector
        self.face_detector = FaceDetectorFactory.create_detector('haar', min_face_size=20)
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # Load database embeddings
        self.load_face_database()
        
    def load_face_database(self):
        """Load face embeddings from database"""
        embeddings_matrix, person_ids = self.db.get_all_embeddings_matrix()
        
        if len(embeddings_matrix) > 0:
            self.face_embeddings = embeddings_matrix
            self.person_ids = person_ids
            print(f"✅ Loaded {len(person_ids)} face embeddings from database")
        else:
            self.face_embeddings = np.array([])
            self.person_ids = []
            print("⚠️  No face embeddings found in database")
            
    def extract_face_embedding(self, face_img):
        """Extract face embedding"""
        try:
            face_tensor = self.transform(face_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.face_model.get_embedding(face_tensor, normalize=True)
            
            return embedding.cpu().numpy().flatten()
        except Exception as e:
            print(f"❌ Error extracting embedding: {e}")
            return np.array([])
    
    def recognize_face_debug(self, face_img):
        """Recognize face with detailed debug info"""
        if len(self.face_embeddings) == 0:
            print("❌ No face embeddings in database to compare against")
            return None, 0.0, {}
        
        # Extract embedding
        embedding = self.extract_face_embedding(face_img)
        if len(embedding) == 0:
            return None, 0.0, {}
        
        # Calculate similarities with all stored faces
        similarities = np.dot(self.face_embeddings, embedding)
        max_similarity = np.max(similarities)
        best_match_idx = np.argmax(similarities)
        
        # Debug info
        debug_info = {
            'embedding_norm': np.linalg.norm(embedding),
            'similarities': similarities,
            'max_similarity': max_similarity,
            'best_match_idx': best_match_idx,
            'person_id': self.person_ids[best_match_idx] if len(self.person_ids) > 0 else None
        }
        
        threshold = self.config.recognition_threshold
        
        if max_similarity >= threshold:
            person_id = self.person_ids[best_match_idx]
            person_info = self.db.get_person_by_id(person_id)
            return person_info, max_similarity, debug_info
        
        return None, max_similarity, debug_info
    
    def test_camera_recognition(self):
        """Test face recognition with live camera"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        print("🎥 Starting camera test...")
        print("📋 Controls:")
        print("   SPACE - Test recognition on current frame")
        print("   Q - Quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect faces
            faces = self.face_detector.detect(frame)
            
            # Draw face boxes
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, "Face detected - Press SPACE to test", 
                           (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            cv2.putText(frame, f"Faces: {len(faces)} | Threshold: {self.config.recognition_threshold:.2f}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Face Recognition Debug', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):  # Space key
                if len(faces) > 0:
                    # Test recognition on first face
                    x, y, w, h = faces[0]
                    face_img = frame[y:y+h, x:x+w]
                    
                    person_info, confidence, debug_info = self.recognize_face_debug(face_img)
                    
                    print("\n" + "="*60)
                    print("🔍 FACE RECOGNITION DEBUG")
                    print("="*60)
                    print(f"Face size: {face_img.shape}")
                    print(f"Embedding norm: {debug_info['embedding_norm']:.4f}")
                    print(f"Recognition threshold: {self.config.recognition_threshold}")
                    print(f"Max similarity: {debug_info['max_similarity']:.4f}")
                    
                    if person_info:
                        print(f"✅ RECOGNIZED: {person_info['name']} (confidence: {confidence:.4f})")
                    else:
                        print(f"❌ NOT RECOGNIZED (similarity too low)")
                    
                    print("\n📊 All similarities:")
                    for i, (person_id, sim) in enumerate(zip(self.person_ids, debug_info['similarities'])):
                        person = self.db.get_person_by_id(person_id)
                        status = "✅ MATCH" if i == debug_info['best_match_idx'] else ""
                        print(f"  {person['name']}: {sim:.4f} {status}")
                    print("="*60)
                else:
                    print("⚠️  No faces detected in frame")
        
        cap.release()
        cv2.destroyAllWindows()
    
    def test_with_unknown_faces(self):
        """Test recognition with collected unknown faces"""
        unknown_dirs = list(Path("data/unknown_faces").glob("unknown_*"))
        
        if not unknown_dirs:
            print("❌ No unknown faces collected yet")
            return
        
        print(f"📂 Found {len(unknown_dirs)} unknown face collections")
        
        for unknown_dir in unknown_dirs[-3:]:  # Test last 3 collections
            print(f"\n🔍 Testing: {unknown_dir.name}")
            
            image_files = list(unknown_dir.glob("*.jpg"))
            if not image_files:
                continue
            
            # Test first image in collection
            img_path = image_files[0]
            img = cv2.imread(str(img_path))
            
            if img is None:
                continue
            
            # Detect face
            faces = self.face_detector.detect(img)
            
            if len(faces) == 0:
                print(f"  ⚠️  No face detected in {img_path.name}")
                continue
            
            # Test recognition
            x, y, w, h = faces[0]
            face_img = img[y:y+h, x:x+w]
            
            person_info, confidence, debug_info = self.recognize_face_debug(face_img)
            
            print(f"  📊 Max similarity: {debug_info['max_similarity']:.4f}")
            if person_info:
                print(f"  ✅ Recognized as: {person_info['name']} (confidence: {confidence:.4f})")
            else:
                print(f"  ❌ Not recognized (threshold: {self.config.recognition_threshold})")


def main():
    print("🔧 Face Recognition Debugger")
    print("="*40)
    
    try:
        debugger = FaceRecognitionDebugger()
        
        print("\nSelect test mode:")
        print("1. Live camera test")
        print("2. Test with unknown faces")
        print("3. Both")
        
        choice = input("\nEnter choice (1-3): ").strip()
        
        if choice == "1":
            debugger.test_camera_recognition()
        elif choice == "2":
            debugger.test_with_unknown_faces()
        elif choice == "3":
            debugger.test_with_unknown_faces()
            input("\nPress Enter to start camera test...")
            debugger.test_camera_recognition()
        else:
            print("Invalid choice")
    
    except KeyboardInterrupt:
        print("\n👋 Debug session ended")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()