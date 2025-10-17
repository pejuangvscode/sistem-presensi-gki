import cv2
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime
import os
import json
from pathlib import Path
from torchvision import transforms
import time

# ===== MobileFaceNet Architecture =====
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

# ===== Face Detection using Haar Cascade =====
class FaceDetector:
    def __init__(self):
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(100, 100)
        )
        return faces

# ===== Attendance System =====
class AttendanceSystem:
    def __init__(self, model_path='mobilefacenet.pth', db_path='face_database.npy', 
                 metadata_path='face_metadata.json', unknown_dir='unknown_faces'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = MobileFaceNet(embedding_size=128)
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Model loaded from {model_path}")
        else:
            print(f"Warning: Model file {model_path} not found. Using untrained model.")
        
        self.model.to(self.device)
        self.model.eval()
        
        # Load face database
        self.db_path = db_path
        self.metadata_path = metadata_path
        self.unknown_dir = unknown_dir
        
        if os.path.exists(db_path) and os.path.exists(metadata_path):
            self.face_db = np.load(db_path)
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            print(f"Loaded {len(self.metadata)} faces from database")
        else:
            self.face_db = np.array([])
            self.metadata = []
            print("No face database found. Starting fresh.")
        
        # Create directory for unknown faces
        Path(unknown_dir).mkdir(exist_ok=True)
        
        # Face preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # Face detector
        self.face_detector = FaceDetector()
        
        # Tracking
        self.attendance_log = {}
        self.unknown_tracker = {}
        self.cooldown_time = 60  # seconds before same person can check in again
        
    def extract_embedding(self, face_img):
        """Extract face embedding using MobileFaceNet"""
        face_tensor = self.transform(face_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embedding = self.model(face_tensor)
        return embedding.cpu().numpy().flatten()
    
    def cosine_similarity(self, emb1, emb2):
        """Calculate cosine similarity between two embeddings"""
        return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    
    def recognize_face(self, face_img, threshold=0.6):
        """Recognize face against database"""
        if len(self.face_db) == 0:
            return None, 0.0
        
        embedding = self.extract_embedding(face_img)
        
        # Calculate similarity with all faces in database
        similarities = [self.cosine_similarity(embedding, db_emb) 
                       for db_emb in self.face_db]
        
        max_similarity = max(similarities)
        
        if max_similarity >= threshold:
            best_match_idx = similarities.index(max_similarity)
            return self.metadata[best_match_idx], max_similarity
        
        return None, max_similarity
    
    def save_unknown_face(self, face_img, frame_buffer):
        """Save unknown face frames for training"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        person_dir = os.path.join(self.unknown_dir, f"unknown_{timestamp}")
        Path(person_dir).mkdir(exist_ok=True)
        
        for idx, frame in enumerate(frame_buffer):
            filename = os.path.join(person_dir, f"frame_{idx:03d}.jpg")
            cv2.imwrite(filename, frame)
        
        print(f"Saved {len(frame_buffer)} frames to {person_dir}")
        return person_dir
    
    def mark_attendance(self, person_info):
        """Mark attendance for a person"""
        name = person_info['name']
        now = datetime.now()
        
        # Check cooldown
        if name in self.attendance_log:
            last_time = self.attendance_log[name]
            if (now - last_time).seconds < self.cooldown_time:
                return False
        
        self.attendance_log[name] = now
        
        # Save to file
        log_file = f"attendance_{now.strftime('%Y%m%d')}.txt"
        with open(log_file, 'a') as f:
            f.write(f"{name},{now.strftime('%H:%M:%S')}\n")
        
        return True
    
    def process_frame(self, frame):
        """Process a single frame"""
        faces = self.face_detector.detect(frame)
        results = []
        
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_img = frame[y:y+h, x:x+w]
            
            # Recognize face
            person_info, confidence = self.recognize_face(face_img)
            
            if person_info:
                # Known person
                name = person_info['name']
                marked = self.mark_attendance(person_info)
                
                # Draw box
                color = (0, 255, 0) if marked else (0, 165, 255)  # Green if marked, Orange if in cooldown
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                
                # Draw label
                label = f"{name} ({confidence:.2f})"
                if marked:
                    label += " - Hadir"
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.6, color, 2)
                
                results.append({
                    'type': 'known',
                    'name': name,
                    'confidence': confidence,
                    'marked': marked,
                    'bbox': (x, y, w, h)
                })
            else:
                # Unknown person - track for frame collection
                face_center = (x + w//2, y + h//2)
                
                # Find if this face is being tracked
                tracked_id = None
                for tid, data in self.unknown_tracker.items():
                    last_center = data['last_center']
                    distance = np.sqrt((face_center[0] - last_center[0])**2 + 
                                     (face_center[1] - last_center[1])**2)
                    if distance < 100:  # Same person if within 100 pixels
                        tracked_id = tid
                        break
                
                if tracked_id is None:
                    # New unknown person
                    tracked_id = len(self.unknown_tracker)
                    self.unknown_tracker[tracked_id] = {
                        'frames': [],
                        'last_center': face_center,
                        'first_seen': time.time()
                    }
                
                # Update tracking
                tracker_data = self.unknown_tracker[tracked_id]
                tracker_data['last_center'] = face_center
                
                # Collect frames
                if len(tracker_data['frames']) < 15:
                    tracker_data['frames'].append(face_img.copy())
                    frame_count = len(tracker_data['frames'])
                    
                    # Draw box
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                    cv2.putText(frame, f"Unknown ({frame_count}/15)", (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    
                    # Save when we have 15 frames
                    if frame_count == 15:
                        saved_dir = self.save_unknown_face(face_img, tracker_data['frames'])
                        print(f"Unknown person detected. Frames saved to: {saved_dir}")
                        cv2.putText(frame, "FRAMES SAVED!", (x, y-30), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                results.append({
                    'type': 'unknown',
                    'confidence': confidence,
                    'frames_collected': len(tracker_data['frames']),
                    'bbox': (x, y, w, h)
                })
        
        # Clean up old unknown trackers
        current_time = time.time()
        to_remove = [tid for tid, data in self.unknown_tracker.items() 
                    if current_time - data['first_seen'] > 10]  # Remove after 10 seconds
        for tid in to_remove:
            del self.unknown_tracker[tid]
        
        return frame, results

# ===== Main Function =====
def main():
    print("=== Sistem Presensi GKI Karawaci ===")
    print("Tekan 'q' untuk keluar")
    print("Tekan 's' untuk screenshot")
    print()
    
    # Initialize system
    system = AttendanceSystem(
        model_path='mobilefacenet.pth',
        db_path='face_database.npy',
        metadata_path='face_metadata.json',
        unknown_dir='unknown_faces'
    )
    
    # Open camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("Error: Tidak dapat membuka kamera")
        return
    
    print("Kamera berhasil dibuka. Sistem berjalan...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Tidak dapat membaca frame")
            break
        
        # Process frame
        processed_frame, results = system.process_frame(frame)
        
        # Display info
        info_text = f"Detected: {len(results)} faces"
        cv2.putText(processed_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show frame
        cv2.imshow('Sistem Presensi GKI Karawaci', processed_frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, processed_frame)
            print(f"Screenshot saved: {filename}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Sistem ditutup")

if __name__ == "__main__":
    main()