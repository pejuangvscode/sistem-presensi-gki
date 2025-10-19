#!/usr/bin/env python3
"""
Enhanced Attendance System with Smart Unknown Face Handling
Automatically handles unknown faces and provides easy registration
"""

import cv2
import numpy as np
import sys
import json
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import get_config
from src.database import AttendanceDatabase
from src.models import create_mobilefacenet
from src.face_detection import FaceDetectorFactory
from src.logger import setup_logging
from torchvision import transforms
import torch


class SmartAttendanceSystem:
    """Enhanced attendance system with smart unknown face handling"""
    
    def __init__(self):
        self.config = get_config()
        self.logger = setup_logging("smart_attendance", self.config.log_file)
        
        # Database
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
        self.reload_face_database()
        
        # Unknown face tracking
        self.unknown_face_cache = defaultdict(list)  # Track unknown faces across frames
        self.unknown_similarity_threshold = 0.3  # Threshold to group similar unknown faces
        self.auto_register_count = 5  # Auto-register after N consistent detections
        
        # Face tracking
        self.face_tracking_buffer = []
        self.last_recognition_time = defaultdict(float)
        
        print("✅ Smart attendance system initialized")
    
    def reload_face_database(self):
        """Reload face database"""
        self.embeddings_matrix, self.person_ids = self.db.get_all_embeddings_matrix()
        self.logger.info(f"✅ Loaded {len(self.embeddings_matrix)} face embeddings from database")
    
    def extract_embedding(self, face_img):
        """Extract face embedding"""
        try:
            face_tensor = self.transform(face_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.model.get_embedding(face_tensor, normalize=True)
            
            return embedding.cpu().numpy().flatten()
        except Exception as e:
            self.logger.error(f"Error extracting embedding: {e}")
            return np.array([])
    
    def recognize_face(self, face_img):
        """Recognize face with enhanced unknown handling"""
        if len(self.embeddings_matrix) == 0:
            return None, 0.0, 'no_database'
        
        # Extract embedding
        embedding = self.extract_embedding(face_img)
        if len(embedding) == 0:
            return None, 0.0, 'extraction_failed'
        
        # Calculate similarities with known faces
        similarities = np.dot(self.embeddings_matrix, embedding)
        max_similarity = np.max(similarities)
        best_match_idx = np.argmax(similarities)
        
        if max_similarity >= self.config.recognition_threshold:
            person_id = self.person_ids[best_match_idx]
            person_info = self.db.get_person_by_id(person_id)
            return person_info, max_similarity, 'recognized'
        
        # Check if this unknown face is similar to previous unknown faces
        unknown_match = self.check_unknown_similarity(embedding)
        if unknown_match:
            return None, max_similarity, f'unknown_repeated_{unknown_match}'
        
        return None, max_similarity, 'unknown_new'
    
    def check_unknown_similarity(self, embedding):
        """Check if unknown face is similar to previously seen unknown faces"""
        for unknown_id, embeddings_list in self.unknown_face_cache.items():
            for cached_embedding in embeddings_list:
                similarity = np.dot(cached_embedding, embedding)
                if similarity >= self.unknown_similarity_threshold:
                    # Add this embedding to the existing unknown group
                    self.unknown_face_cache[unknown_id].append(embedding)
                    return unknown_id
        
        # This is a new unknown face, create new group
        new_unknown_id = len(self.unknown_face_cache) + 1
        self.unknown_face_cache[new_unknown_id] = [embedding]
        return None
    
    def auto_register_frequent_unknown(self, unknown_id):
        """Auto-register unknown face that appears frequently"""
        if len(self.unknown_face_cache[unknown_id]) >= self.auto_register_count:
            print(f"\n🤖 AUTO-REGISTRATION CANDIDATE")
            print(f"Unknown face #{unknown_id} detected {len(self.unknown_face_cache[unknown_id])} times")
            print("Options:")
            print("1. Register as new person")
            print("2. Skip auto-registration") 
            print("3. Show unknown faces for manual review")
            
            choice = input("Enter choice (1-3): ").strip()
            
            if choice == "1":
                name = input("Enter person name: ").strip()
                if name:
                    self.register_unknown_as_person(unknown_id, name)
                    return True
            elif choice == "3":
                self.show_unknown_faces_review()
        
        return False
    
    def register_unknown_as_person(self, unknown_id, name, department="Unknown", position="Unknown"):
        """Register unknown face group as a new person"""
        try:
            # Add person to database
            person_id = self.db.add_person(name, department=department, position=position)
            
            # Add all cached embeddings for this unknown face
            embeddings = self.unknown_face_cache[unknown_id]
            for embedding in embeddings:
                self.db.add_face_embedding(person_id, embedding)
            
            # Reload database
            self.reload_face_database()
            
            # Clear from cache
            del self.unknown_face_cache[unknown_id]
            
            print(f"✅ Registered unknown face #{unknown_id} as {name} with {len(embeddings)} embeddings")
            self.logger.info(f"Auto-registered unknown face #{unknown_id} as {name}")
            
            return True
        
        except Exception as e:
            print(f"❌ Failed to register unknown face: {e}")
            self.logger.error(f"Failed to register unknown face #{unknown_id}: {e}")
            return False
    
    def show_unknown_faces_review(self):
        """Show unknown faces for manual review"""
        unknown_dirs = list(Path("data/unknown_faces").glob("unknown_*"))
        
        if not unknown_dirs:
            print("No unknown faces found")
            return
        
        print(f"\n📂 Found {len(unknown_dirs)} unknown face collections:")
        for i, unknown_dir in enumerate(unknown_dirs[:5]):  # Show first 5
            print(f"{i+1}. {unknown_dir.name}")
        
        try:
            choice = int(input(f"Select collection to review (1-{min(5, len(unknown_dirs))}): "))
            if 1 <= choice <= len(unknown_dirs):
                selected_dir = unknown_dirs[choice-1]
                self.review_unknown_collection(selected_dir)
        except (ValueError, IndexError):
            print("Invalid selection")
    
    def review_unknown_collection(self, unknown_dir):
        """Review specific unknown face collection"""
        image_files = list(unknown_dir.glob("*.jpg"))
        
        if not image_files:
            print(f"No images found in {unknown_dir}")
            return
        
        print(f"\n🔍 Reviewing {unknown_dir.name}")
        print(f"Found {len(image_files)} images")
        
        # Show first few images
        for i, img_path in enumerate(image_files[:3]):
            img = cv2.imread(str(img_path))
            if img is not None:
                cv2.imshow(f'Unknown Face {i+1}', img)
        
        print("Options:")
        print("1. Register as new person")
        print("2. Skip this collection")
        print("3. Delete this collection")
        
        cv2.waitKey(2000)  # Show for 2 seconds
        cv2.destroyAllWindows()
        
        choice = input("Enter choice (1-3): ").strip()
        
        if choice == "1":
            name = input("Enter person name: ").strip()
            department = input("Enter department (default: Unknown): ").strip() or "Unknown"
            
            if name:
                self.register_unknown_collection_as_person(unknown_dir, name, department)
        elif choice == "3":
            confirm = input("Are you sure you want to delete this collection? (yes/no): ").strip().lower()
            if confirm == "yes":
                import shutil
                shutil.rmtree(unknown_dir)
                print(f"✅ Deleted {unknown_dir.name}")
    
    def register_unknown_collection_as_person(self, unknown_dir, name, department="Unknown", position="Unknown"):
        """Register unknown face collection as new person"""
        try:
            # Add person to database
            person_id = self.db.add_person(name, department=department, position=position)
            
            # Process images from the collection
            image_files = list(unknown_dir.glob("*.jpg"))
            embeddings_added = 0
            
            for img_path in image_files:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                # Detect face
                faces = self.face_detector.detect(img)
                if len(faces) == 0:
                    continue
                
                # Use largest face
                x, y, w, h = faces[0]
                face_img = img[y:y+h, x:x+w]
                
                # Extract embedding
                embedding = self.extract_embedding(face_img)
                if len(embedding) > 0:
                    self.db.add_face_embedding(person_id, embedding)
                    embeddings_added += 1
            
            # Reload database
            self.reload_face_database()
            
            print(f"✅ Registered {name} with {embeddings_added} face embeddings")
            self.logger.info(f"Registered unknown collection {unknown_dir.name} as {name}")
            
            return True
        
        except Exception as e:
            print(f"❌ Failed to register unknown collection: {e}")
            self.logger.error(f"Failed to register unknown collection {unknown_dir.name}: {e}")
            return False
    
    def process_frame(self, frame):
        """Process single frame for face recognition"""
        faces = self.face_detector.detect(frame)
        results = []
        
        for i, (x, y, w, h) in enumerate(faces):
            face_img = frame[y:y+h, x:x+w]
            
            # Recognize face
            person_info, confidence, status = self.recognize_face(face_img)
            
            result = {
                'bbox': (x, y, w, h),
                'person_info': person_info,
                'confidence': confidence,
                'status': status,
                'recognized': person_info is not None
            }
            
            # Handle recognition result
            if person_info:
                # Recognized person - mark attendance if not recent
                current_time = datetime.now().timestamp()
                last_time = self.last_recognition_time.get(person_info['id'], 0)
                
                if current_time - last_time > 30:  # 30 seconds cooldown
                    try:
                        self.db.mark_attendance(person_info['id'], float(confidence))
                        print(f"✅ Attendance marked: {person_info['name']} (confidence: {confidence:.3f})")
                        self.logger.info(f"Attendance marked: {person_info['name']} (confidence: {confidence:.3f})")
                        self.last_recognition_time[person_info['id']] = current_time
                    except Exception as e:
                        print(f"❌ Failed to mark attendance: {e}")
                        self.logger.error(f"Failed to mark attendance for {person_info['name']}: {e}")
            
            elif 'unknown_repeated' in status:
                # Check for auto-registration
                unknown_id = int(status.split('_')[-1])
                if len(self.unknown_face_cache[unknown_id]) % self.auto_register_count == 0:
                    # Prompt for registration every N detections
                    print(f"\n🤖 Unknown face #{unknown_id} detected {len(self.unknown_face_cache[unknown_id])} times")
                    print("Consider registering this person. Press 'R' during video to register unknown faces.")
            
            results.append(result)
        
        return results
    
    def run_attendance_system(self):
        """Run the main attendance system"""
        print("🚀 Starting Smart Attendance System...")
        print("📋 Controls:")
        print("   Q - Quit")
        print("   R - Register unknown faces") 
        print("   S - Show statistics")
        print("   C - Clear unknown face cache")
        
        cap = cv2.VideoCapture(self.config.camera_source)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                results = self.process_frame(frame)
                
                # Draw results
                for result in results:
                    x, y, w, h = result['bbox']
                    
                    if result['recognized']:
                        color = (0, 255, 0)  # Green for recognized
                        name = result['person_info']['name']
                        label = f"{name} ({result['confidence']:.3f})"
                    else:
                        color = (0, 0, 255)  # Red for unknown
                        label = f"Unknown ({result['confidence']:.3f})"
                    
                    # Draw bounding box and label
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    
                    # Label background
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    cv2.rectangle(frame, (x, y-30), (x+label_size[0]+10, y), color, -1)
                    cv2.putText(frame, label, (x+5, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Show status info
                status_text = f"Known: {len(self.embeddings_matrix)} embeddings | Unknown cache: {len(self.unknown_face_cache)} groups"
                cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                
                cv2.imshow('Smart Attendance System', frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.show_unknown_faces_review()
                elif key == ord('s'):
                    self.show_statistics()
                elif key == ord('c'):
                    self.unknown_face_cache.clear()
                    print("🗑️  Cleared unknown face cache")
        
        except KeyboardInterrupt:
            print("\n👋 System interrupted by user")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Smart attendance system stopped")
    
    def show_statistics(self):
        """Show current system statistics"""
        stats = self.db.get_database_statistics()
        print("\n📊 SYSTEM STATISTICS")
        print("="*40)
        print(f"Total People: {stats['total_people']}")
        print(f"Total Embeddings: {stats['total_embeddings']}")
        print(f"Today's Attendance: {stats['today_attendance']}")
        print(f"Unknown Cache Groups: {len(self.unknown_face_cache)}")
        
        for unknown_id, embeddings in self.unknown_face_cache.items():
            print(f"  Unknown #{unknown_id}: {len(embeddings)} detections")
        print("="*40)


def main():
    """Main function"""
    try:
        system = SmartAttendanceSystem()
        system.run_attendance_system()
    
    except Exception as e:
        print(f"❌ System error: {e}")


if __name__ == "__main__":
    main()