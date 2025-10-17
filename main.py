#!/usr/bin/env python3
"""
Main Attendance System for GKI Karawaci
Sistem Presensi Otomatis menggunakan Face Recognition
"""

import sys
import cv2
import numpy as np
import torch
import time
from datetime import datetime, timedelta
from pathlib import Path
import argparse
from typing import List, Dict, Any, Optional, Tuple
import threading
import queue
import signal

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import our modules
try:
    from src.config import get_config, Config
    from src.database import AttendanceDatabase
    from src.models import create_mobilefacenet
    from src.face_detection import FaceDetectorFactory
    from src.logger import initialize_logging, get_logger, log_attendance, log_error
    from torchvision import transforms
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Please run setup first: python setup.py")
    sys.exit(1)


class FaceTracker:
    """Track faces across frames for unknown face collection"""
    
    def __init__(self, max_tracking_distance: int = 100, timeout: int = 10):
        self.trackers: Dict[int, Dict[str, Any]] = {}
        self.next_id = 0
        self.max_distance = max_tracking_distance
        self.timeout = timeout
    
    def update(self, faces: List[Tuple[int, int, int, int]]) -> Dict[int, Dict[str, Any]]:
        """Update trackers with new face detections"""
        current_time = time.time()
        
        # Match faces to existing trackers
        matched_trackers = set()
        
        for face_bbox in faces:
            x, y, w, h = face_bbox
            face_center = (x + w//2, y + h//2)
            
            # Find closest tracker
            best_tracker = None
            min_distance = float('inf')
            
            for tracker_id, tracker_data in self.trackers.items():
                if tracker_id in matched_trackers:
                    continue
                
                last_center = tracker_data['last_center']
                distance = np.sqrt((face_center[0] - last_center[0])**2 + 
                                 (face_center[1] - last_center[1])**2)
                
                if distance < self.max_distance and distance < min_distance:
                    min_distance = distance
                    best_tracker = tracker_id
            
            if best_tracker is not None:
                # Update existing tracker
                self.trackers[best_tracker]['last_center'] = face_center
                self.trackers[best_tracker]['last_seen'] = current_time
                self.trackers[best_tracker]['bbox'] = face_bbox
                matched_trackers.add(best_tracker)
            else:
                # Create new tracker
                self.trackers[self.next_id] = {
                    'last_center': face_center,
                    'last_seen': current_time,
                    'first_seen': current_time,
                    'frames': [],
                    'bbox': face_bbox,
                    'frames_collected': 0
                }
                self.next_id += 1
        
        # Remove old trackers
        to_remove = []
        for tracker_id, tracker_data in self.trackers.items():
            if current_time - tracker_data['last_seen'] > self.timeout:
                to_remove.append(tracker_id)
        
        for tracker_id in to_remove:
            del self.trackers[tracker_id]
        
        return self.trackers
    
    def add_frame_to_tracker(self, tracker_id: int, face_img: np.ndarray) -> int:
        """Add face image to tracker's frame collection"""
        if tracker_id in self.trackers:
            tracker = self.trackers[tracker_id]
            tracker['frames'].append(face_img.copy())
            tracker['frames_collected'] = len(tracker['frames'])
            return tracker['frames_collected']
        return 0
    
    def get_tracker_frames(self, tracker_id: int) -> List[np.ndarray]:
        """Get all collected frames for a tracker"""
        if tracker_id in self.trackers:
            return self.trackers[tracker_id]['frames']
        return []


class AttendanceSystemMain:
    """Main attendance system class"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        # Load configuration
        self.config = get_config(config_path)
        
        # Initialize logging with proper config structure
        logging_config = {
            'level': self.config.log_level,
            'file_path': self.config.log_file,
            'max_file_size_mb': self.config.get('logging.max_file_size_mb', 10),
            'backup_count': self.config.get('logging.backup_count', 5),
            'console_output': True,
            'format': '%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s',
            'date_format': '%Y-%m-%d %H:%M:%S'
        }
        
        self.logger_system = initialize_logging(logging_config)
        
        self.logger = get_logger('main')
        
        # Initialize components
        self.db = AttendanceDatabase(self.config.database_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Face processing components
        self.face_model = None
        self.face_detector = None
        self.transform = None
        
        # Runtime data
        self.face_embeddings = None
        self.person_ids = None
        self.face_tracker = FaceTracker(
            max_tracking_distance=self.config.get('unknown_face_collection.max_tracking_distance', 100),
            timeout=self.config.get('unknown_face_collection.tracking_timeout', 10)
        )
        
        # Performance tracking
        self.frame_count = 0
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.fps = 0.0
        
        # Control flags
        self.running = False
        self.paused = False
        
        # Setup signal handling
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self.logger.info("Attendance system initialized")
    
    def _signal_handler(self, signum, frame):
        """Handle system signals for graceful shutdown"""
        self.logger.info(f"Received signal {signum}, shutting down...")
        self.stop()
    
    def initialize_face_processing(self) -> bool:
        """Initialize face recognition components"""
        try:
            self.logger.info("Initializing face processing components...")
            
            # Load face recognition model
            self.face_model = create_mobilefacenet(
                embedding_size=self.config.embedding_size,
                pretrained=self.config.model_path,
                device=str(self.device)
            )
            self.face_model.eval()
            
            # Initialize face detector
            detector_type = self.config.get('model.face_detection.type', 'haar')
            min_face_size = self.config.get('model.face_detection.min_face_size', 40)
            
            self.face_detector = FaceDetectorFactory.create_detector(
                detector_type,
                min_face_size=min_face_size
            )
            
            # Setup image preprocessing
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((112, 112)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            
            # Load face database
            self.reload_face_database()
            
            self.logger.info("✅ Face processing initialized successfully")
            return True
            
        except Exception as e:
            log_error(e, "initialize_face_processing")
            return False
    
    def reload_face_database(self) -> None:
        """Reload face embeddings from database"""
        try:
            embeddings_matrix, person_ids = self.db.get_all_embeddings_matrix()
            
            if len(embeddings_matrix) > 0:
                self.face_embeddings = embeddings_matrix
                self.person_ids = person_ids
                self.logger.info(f"✅ Loaded {len(person_ids)} face embeddings from database")
            else:
                self.face_embeddings = np.array([])
                self.person_ids = []
                self.logger.warning("⚠️  No face embeddings found in database")
                
        except Exception as e:
            log_error(e, "reload_face_database")
            self.face_embeddings = np.array([])
            self.person_ids = []
    
    def extract_face_embedding(self, face_img: np.ndarray) -> np.ndarray:
        """Extract face embedding using the model"""
        try:
            face_tensor = self.transform(face_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.face_model.get_embedding(face_tensor, normalize=True)
            
            return embedding.cpu().numpy().flatten()
            
        except Exception as e:
            log_error(e, "extract_face_embedding")
            return np.array([])
    
    def recognize_face(self, face_img: np.ndarray) -> Tuple[Optional[Dict[str, Any]], float]:
        """Recognize a face against the database"""
        try:
            if len(self.face_embeddings) == 0:
                return None, 0.0
            
            # Extract embedding
            embedding = self.extract_face_embedding(face_img)
            if len(embedding) == 0:
                return None, 0.0
            
            # Calculate similarities
            similarities = np.dot(self.face_embeddings, embedding)
            max_similarity = np.max(similarities)
            
            threshold = self.config.recognition_threshold
            
            if max_similarity >= threshold:
                best_match_idx = np.argmax(similarities)
                person_id = self.person_ids[best_match_idx]
                
                # Get person info
                person_info = self.db.get_person_by_id(person_id)
                
                return person_info, max_similarity
            
            return None, max_similarity
            
        except Exception as e:
            log_error(e, "recognize_face")
            return None, 0.0
    
    def mark_attendance(self, person_info: Dict[str, Any], confidence: float) -> bool:
        """Mark attendance for a person"""
        try:
            person_id = person_info['id']
            person_name = person_info['name']
            
            # Check cooldown
            cooldown_minutes = self.config.attendance_cooldown
            
            if self.db.check_recent_attendance(person_id, cooldown_minutes):
                return False  # Still in cooldown
            
            # Mark attendance in database
            attendance_id = self.db.mark_attendance(
                person_id=person_id,
                confidence=confidence,
                detection_method='mobilefacenet',
                location='main_entrance'
            )
            
            # Log attendance event
            log_attendance(
                person_name=person_name,
                person_id=person_id,
                confidence=confidence,
                method='mobilefacenet',
                location='main_entrance',
                additional_data={'attendance_id': attendance_id}
            )
            
            self.logger.info(f"✅ Attendance marked: {person_name} (confidence: {confidence:.3f})")
            return True
            
        except Exception as e:
            log_error(e, f"mark_attendance for {person_info.get('name', 'Unknown')}")
            return False
    
    def process_unknown_face(self, tracker_id: int, face_img: np.ndarray) -> bool:
        """Process and collect unknown faces"""
        try:
            max_frames = self.config.unknown_frames_count
            frames_collected = self.face_tracker.add_frame_to_tracker(tracker_id, face_img)
            
            if frames_collected >= max_frames:
                # Save unknown face data
                frames = self.face_tracker.get_tracker_frames(tracker_id)
                
                if frames:
                    # Save frames to unknown_faces directory
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    unknown_dir = Path("data/unknown_faces") / f"unknown_{timestamp}_{tracker_id}"
                    unknown_dir.mkdir(parents=True, exist_ok=True)
                    
                    image_paths = []
                    for i, frame in enumerate(frames):
                        img_path = unknown_dir / f"frame_{i:03d}.jpg"
                        cv2.imwrite(str(img_path), frame)
                        image_paths.append(str(img_path))
                    
                    # Extract embedding for the best frame (middle frame)
                    best_frame = frames[len(frames)//2]
                    embedding = self.extract_face_embedding(best_frame)
                    
                    # Save to database
                    unknown_id = self.db.add_unknown_face(
                        image_paths=image_paths,
                        embedding=embedding if len(embedding) > 0 else None,
                        notes=f"Auto-collected from tracker {tracker_id}"
                    )
                    
                    self.logger_system.log_unknown_face(
                        num_frames=len(frames),
                        tracking_id=str(tracker_id),
                        save_location=str(unknown_dir)
                    )
                    
                    return True
            
            return False
            
        except Exception as e:
            log_error(e, f"process_unknown_face for tracker {tracker_id}")
            return False
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame for face recognition"""
        try:
            start_time = time.time()
            
            # Detect faces
            faces = self.face_detector.detect(frame)
            
            detection_time = (time.time() - start_time) * 1000
            
            # Log face detection
            self.logger_system.log_face_detection(
                num_faces=len(faces),
                detection_time_ms=detection_time,
                method=self.config.get('model.face_detection.type', 'haar'),
                frame_size=frame.shape[:2]
            )
            
            # Update face tracking
            self.face_tracker.update(faces)
            
            # Process each face
            for face_bbox in faces:
                x, y, w, h = face_bbox
                
                # Extract face ROI
                face_img = frame[y:y+h, x:x+w]
                
                # Recognize face
                person_info, confidence = self.recognize_face(face_img)
                
                if person_info:
                    # Known person
                    person_name = person_info['name']
                    marked = self.mark_attendance(person_info, confidence)
                    
                    # Draw bounding box
                    if marked:
                        color = self.config.box_colors['known_present']
                        label = f"{person_name} - HADIR ({confidence:.2f})"
                    else:
                        color = self.config.box_colors['known_cooldown']
                        label = f"{person_name} - Cooldown ({confidence:.2f})"
                    
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.6, color, 2)
                else:
                    # Unknown person - process with tracking
                    # Find tracker for this face
                    face_center = (x + w//2, y + h//2)
                    tracker_id = None
                    
                    for tid, tracker_data in self.face_tracker.trackers.items():
                        last_center = tracker_data['last_center']
                        distance = np.sqrt((face_center[0] - last_center[0])**2 + 
                                         (face_center[1] - last_center[1])**2)
                        if distance < 50:  # Close enough
                            tracker_id = tid
                            break
                    
                    if tracker_id is not None:
                        frames_collected = self.face_tracker.trackers[tracker_id]['frames_collected']
                        max_frames = self.config.unknown_frames_count
                        
                        if frames_collected < max_frames:
                            # Still collecting frames
                            self.process_unknown_face(tracker_id, face_img)
                            color = self.config.box_colors['unknown']
                            label = f"Unknown ({frames_collected}/{max_frames})"
                        else:
                            # Collection complete
                            color = (0, 255, 255)  # Yellow - completed
                            label = f"Unknown - Saved"
                        
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.6, color, 2)
            
            return frame
            
        except Exception as e:
            log_error(e, "process_frame")
            return frame
    
    def update_fps(self) -> None:
        """Update FPS counter"""
        self.frame_count += 1
        current_time = time.time()
        
        if current_time - self.last_fps_time >= 1.0:
            self.fps = self.frame_count / (current_time - self.last_fps_time)
            self.frame_count = 0
            self.last_fps_time = current_time
    
    def draw_ui_info(self, frame: np.ndarray) -> np.ndarray:
        """Draw UI information on frame"""
        try:
            height, width = frame.shape[:2]
            
            # Title
            title = self.config.get('ui.window_title', 'Sistem Presensi GKI Karawaci')
            cv2.putText(frame, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (255, 255, 255), 2)
            
            # FPS
            if self.config.get('ui.show_fps', True):
                fps_text = f"FPS: {self.fps:.1f}"
                cv2.putText(frame, fps_text, (width-120, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.6, (0, 255, 0), 2)
            
            # Statistics
            stats = self.db.get_statistics()
            stats_text = f"People: {stats['total_people']} | Today: {stats['today_attendance']}"
            cv2.putText(frame, stats_text, (10, height-20), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (255, 255, 255), 1)
            
            # Controls
            controls_text = "Controls: Q=Quit, S=Screenshot, R=Reload DB, P=Pause"
            cv2.putText(frame, controls_text, (10, height-5), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.4, (200, 200, 200), 1)
            
            return frame
            
        except Exception as e:
            log_error(e, "draw_ui_info")
            return frame
    
    def start(self) -> bool:
        """Start the attendance system"""
        try:
            self.logger.info("🚀 Starting attendance system...")
            
            # Initialize components
            if not self.initialize_face_processing():
                return False
            
            # Log system start
            self.logger_system.log_system_start({
                'config_file': 'config/config.yaml',
                'model_path': self.config.model_path,
                'database_path': self.config.database_path,
                'camera_source': self.config.camera_source,
                'recognition_threshold': self.config.recognition_threshold,
                'device': str(self.device)
            })
            
            # Initialize camera
            cap = cv2.VideoCapture(self.config.camera_source)
            
            if not cap.isOpened():
                self.logger.error("❌ Failed to open camera")
                return False
            
            # Set camera properties
            camera_width, camera_height = self.config.camera_resolution
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_height)
            
            self.logger_system.log_camera_event("OPENED", f"Resolution: {camera_width}x{camera_height}")
            
            self.running = True
            self.logger.info("✅ Attendance system started successfully")
            
            # Main processing loop
            while self.running:
                ret, frame = cap.read()
                
                if not ret:
                    self.logger.error("❌ Failed to read camera frame")
                    break
                
                if not self.paused:
                    # Process frame
                    processed_frame = self.process_frame(frame)
                    
                    # Update FPS
                    self.update_fps()
                    
                    # Draw UI
                    processed_frame = self.draw_ui_info(processed_frame)
                else:
                    processed_frame = frame
                    # Draw pause indicator
                    cv2.putText(processed_frame, "PAUSED - Press P to resume", 
                               (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                # Show frame
                cv2.imshow('Sistem Presensi GKI Karawaci', processed_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord('s') or key == ord('S'):
                    # Screenshot
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    filename = f"screenshot_{timestamp}.jpg"
                    cv2.imwrite(filename, processed_frame)
                    self.logger.info(f"📸 Screenshot saved: {filename}")
                elif key == ord('r') or key == ord('R'):
                    # Reload database
                    self.reload_face_database()
                    self.logger.info("🔄 Face database reloaded")
                elif key == ord('p') or key == ord('P'):
                    # Toggle pause
                    self.paused = not self.paused
                    self.logger.info(f"⏸️  System {'paused' if self.paused else 'resumed'}")
            
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            self.logger_system.log_camera_event("CLOSED")
            
            return True
            
        except Exception as e:
            log_error(e, "start")
            return False
        finally:
            self.running = False
            self.logger_system.log_system_stop()
    
    def stop(self):
        """Stop the attendance system"""
        self.running = False
        self.logger.info("🛑 Stopping attendance system...")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='GKI Karawaci Attendance System')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Configuration file path')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode')
    
    args = parser.parse_args()
    
    print("="*60)
    print("🏛️  SISTEM PRESENSI GKI KARAWACI")
    print("="*60)
    print("⚡ Face Recognition Attendance System")
    print("🤖 Powered by MobileFaceNet + PyTorch")
    print()
    print("📋 Controls:")
    print("   Q - Quit system")
    print("   S - Take screenshot") 
    print("   R - Reload face database")
    print("   P - Pause/Resume")
    print()
    print("🚀 Starting system...")
    print("="*60)
    
    try:
        # Initialize and start system
        system = AttendanceSystemMain(args.config)
        
        success = system.start()
        
        if success:
            print("\n✅ System stopped successfully")
        else:
            print("\n❌ System encountered errors")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\n👋 System interrupted by user")
    except Exception as e:
        print(f"\n\n❌ System failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()