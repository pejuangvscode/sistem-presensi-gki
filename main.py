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
        self.strict_mode = True  # Enable strict mode by default for better accuracy
        self.ultra_strict = False  # Ultra strict mode for extreme accuracy
        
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
                
                # Analyze database for threshold optimization
                self._analyze_database_similarities()
            else:
                self.face_embeddings = np.array([])
                self.person_ids = []
                self.logger.warning("⚠️  No face embeddings found in database")
                
        except Exception as e:
            log_error(e, "reload_face_database")
            self.face_embeddings = np.array([])
            self.person_ids = []

    def _calculate_minimum_cross_person_similarity(self) -> Optional[float]:
        """Calculate minimum similarity between different people in database"""
        if len(self.face_embeddings) < 2:
            return None
        
        cross_person_sims = []
        for i in range(len(self.face_embeddings)):
            for j in range(i + 1, len(self.face_embeddings)):
                if self.person_ids[i] != self.person_ids[j]:  # Different people
                    sim = np.dot(self.face_embeddings[i], self.face_embeddings[j])
                    cross_person_sims.append(sim)
        
        return min(cross_person_sims) if cross_person_sims else None

    def _extract_multiple_embeddings(self, face_img: np.ndarray) -> List[np.ndarray]:
        """Extract multiple embeddings with different augmentations for robustness"""
        embeddings = []
        
        try:
            # Original face
            embedding1 = self.extract_face_embedding(face_img)
            if len(embedding1) > 0 and np.std(embedding1) > 0.01:  # Quality check
                embeddings.append(embedding1)
            
            # Slightly different preprocessing variations
            variations = []
            
            # Variation 1: Different brightness
            if face_img.dtype == np.uint8:
                bright_face = np.clip(face_img.astype(np.float32) * 1.1, 0, 255).astype(np.uint8)
                variations.append(bright_face)
            
            # Variation 2: Different contrast
            if face_img.dtype == np.uint8:
                contrast_face = cv2.convertScaleAbs(face_img, alpha=1.2, beta=10)
                variations.append(contrast_face)
            
            # Extract embeddings from variations
            for var_face in variations:
                var_embedding = self.extract_face_embedding(var_face)
                if len(var_embedding) > 0 and np.std(var_embedding) > 0.01:
                    embeddings.append(var_embedding)
            
            # Filter out low-quality embeddings
            quality_embeddings = []
            for emb in embeddings:
                if len(emb) > 0:
                    # Check embedding quality
                    norm = np.linalg.norm(emb)
                    std_dev = np.std(emb)
                    
                    # Good embedding should have reasonable variance and proper norm
                    if 0.8 <= norm <= 1.2 and std_dev > 0.01:
                        quality_embeddings.append(emb)
            
            self.logger.debug(f"Generated {len(embeddings)} embeddings, {len(quality_embeddings)} high quality")
            
            return quality_embeddings if quality_embeddings else embeddings
            
        except Exception as e:
            log_error(e, "_extract_multiple_embeddings")
            return []

    def _select_best_embedding(self, embeddings: List[np.ndarray]) -> np.ndarray:
        """Select the best embedding from multiple candidates"""
        if len(embeddings) == 1:
            return embeddings[0]
        
        if len(embeddings) == 0:
            return np.array([])
        
        # Score embeddings based on quality metrics
        scores = []
        for emb in embeddings:
            # Higher standard deviation = more discriminative features
            std_score = np.std(emb)
            
            # Proper normalization score (closer to 1.0 is better for normalized embeddings)
            norm = np.linalg.norm(emb)
            norm_score = 1.0 - abs(1.0 - norm)
            
            # Combined score
            total_score = std_score + norm_score
            scores.append(total_score)
        
        # Return embedding with highest score
        best_idx = np.argmax(scores)
        
        self.logger.debug(f"Selected embedding {best_idx} with score {scores[best_idx]:.4f}")
        
        return embeddings[best_idx]

    def _calculate_robust_similarities(self, query_embedding: np.ndarray) -> np.ndarray:
        """Calculate robust similarities using multiple metrics"""
        try:
            # Cosine similarity (standard)
            cosine_sims = np.dot(self.face_embeddings, query_embedding)
            
            # Euclidean distance converted to similarity
            euclidean_dists = np.linalg.norm(self.face_embeddings - query_embedding, axis=1)
            max_dist = np.max(euclidean_dists) + 1e-8
            euclidean_sims = 1 - (euclidean_dists / max_dist)
            
            # Pearson correlation
            pearson_sims = []
            for db_embedding in self.face_embeddings:
                corr = np.corrcoef(db_embedding, query_embedding)[0, 1]
                pearson_sims.append(corr if not np.isnan(corr) else 0.0)
            pearson_sims = np.array(pearson_sims)
            
            # Weighted combination (cosine has highest weight as it's most reliable)
            combined_similarities = (
                0.6 * cosine_sims + 
                0.3 * euclidean_sims + 
                0.1 * pearson_sims
            )
            
            # Log similarity details for debugging
            max_idx = np.argmax(combined_similarities)
            self.logger.debug(f"Similarity metrics for best match:")
            self.logger.debug(f"  Cosine: {cosine_sims[max_idx]:.4f}")
            self.logger.debug(f"  Euclidean: {euclidean_sims[max_idx]:.4f}")
            self.logger.debug(f"  Pearson: {pearson_sims[max_idx]:.4f}")
            self.logger.debug(f"  Combined: {combined_similarities[max_idx]:.4f}")
            
            return combined_similarities
            
        except Exception as e:
            self.logger.error(f"Robust similarity calculation failed: {e}")
            # Fallback to simple cosine similarity
            return np.dot(self.face_embeddings, query_embedding)

    def _analyze_database_similarities(self) -> None:
        """Analyze similarity distribution in database for threshold optimization"""
        if len(self.face_embeddings) < 2:
            return
        
        same_person_sims = []
        different_person_sims = []
        
        for i in range(len(self.face_embeddings)):
            for j in range(i + 1, len(self.face_embeddings)):
                sim = np.dot(self.face_embeddings[i], self.face_embeddings[j])
                
                if self.person_ids[i] == self.person_ids[j]:
                    same_person_sims.append(sim)
                else:
                    different_person_sims.append(sim)
        
        self.logger.info("📊 Database Similarity Analysis:")
        if same_person_sims:
            self.logger.info(f"   Same person - Min: {min(same_person_sims):.4f}, "
                           f"Max: {max(same_person_sims):.4f}, Mean: {np.mean(same_person_sims):.4f}")
        
        if different_person_sims:
            self.logger.info(f"   Different people - Min: {min(different_person_sims):.4f}, "
                           f"Max: {max(different_person_sims):.4f}, Mean: {np.mean(different_person_sims):.4f}")
            
            max_diff_sim = max(different_person_sims)
            recommended_threshold = max_diff_sim + 0.02
            self.logger.warning(f"🎯 RECOMMENDED THRESHOLD: {recommended_threshold:.4f} "
                              f"(to prevent false positives)")
        else:
            self.logger.warning("⚠️  No cross-person comparisons available - using ultra-strict threshold")
    
    def extract_face_embedding(self, face_img: np.ndarray) -> np.ndarray:
        """Extract face embedding using enhanced preprocessing"""
        try:
            # Enhanced face preprocessing
            processed_face = self._preprocess_face_advanced(face_img)
            if processed_face is None:
                return np.array([])
            
            face_tensor = self.transform(processed_face).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.face_model.get_embedding(face_tensor, normalize=True)
            
            # Add embedding quality check
            embedding_np = embedding.cpu().numpy().flatten()
            
            # Check if embedding is degenerate (all very similar values)
            if np.std(embedding_np) < 0.01:
                self.logger.warning("Low quality embedding detected - may cause recognition issues")
            
            return embedding_np
            
        except Exception as e:
            log_error(e, "extract_face_embedding")
            return np.array([])

    def _preprocess_face_advanced(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Advanced face preprocessing with better normalization and alignment"""
        try:
            if face_img.size == 0:
                return None
            
            # Ensure minimum face size
            if face_img.shape[0] < 40 or face_img.shape[1] < 40:
                self.logger.warning(f"Face too small: {face_img.shape}")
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
            log_error(e, "_preprocess_face_advanced")
            return None

    def _normalize_illumination(self, face_img: np.ndarray) -> np.ndarray:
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
            self.logger.warning(f"Illumination normalization failed: {e}")
            return face_img
    
    def recognize_face(self, face_img: np.ndarray) -> Tuple[Optional[Dict[str, Any]], float]:
        """Recognize a face against the database with enhanced validation"""
        try:
            if len(self.face_embeddings) == 0:
                return None, 0.0
            
            # Extract multiple embeddings for robustness
            embeddings = self._extract_multiple_embeddings(face_img)
            if len(embeddings) == 0:
                return None, 0.0
            
            # Use the best embedding (highest quality)
            embedding = self._select_best_embedding(embeddings)
            
            # Calculate similarities using multiple metrics
            similarities = self._calculate_robust_similarities(embedding)
            max_similarity = np.max(similarities)
            
            # Ultra-strict threshold calculation based on actual data analysis
            base_threshold = self.config.recognition_threshold
            unique_people = len(set(self.person_ids))
            
            # Calculate adaptive threshold based on existing similarities
            if len(self.face_embeddings) > 1:
                # Calculate minimum similarity between different people in database
                min_cross_person_sim = self._calculate_minimum_cross_person_similarity()
                
                if min_cross_person_sim is not None:
                    # Set threshold above the minimum cross-person similarity
                    adaptive_threshold = min(min_cross_person_sim + 0.02, 0.95)
                    self.logger.info(f"Adaptive threshold based on data: {adaptive_threshold:.4f} "
                                   f"(min cross-person sim: {min_cross_person_sim:.4f})")
                else:
                    adaptive_threshold = 0.6  # Very high for single person
            else:
                adaptive_threshold = 0.6
            
            # Choose the most restrictive threshold
            if unique_people <= 2:
                # Very few people - be extremely strict
                dynamic_threshold = max(base_threshold, adaptive_threshold, 0.6)
                self.logger.warning(f"Few people in database ({unique_people}) - ULTRA STRICT: {dynamic_threshold:.3f}")
            else:
                dynamic_threshold = max(base_threshold, adaptive_threshold)
            
            # Apply strict mode if enabled
            if self.ultra_strict:
                dynamic_threshold = max(dynamic_threshold, 0.95)  # Minimum 0.95 in ultra strict mode
                self.logger.info(f"ULTRA STRICT mode - final threshold: {dynamic_threshold:.3f}")
            elif self.strict_mode:
                dynamic_threshold = max(dynamic_threshold, 0.9)  # Minimum 0.9 in strict mode
                self.logger.info(f"Strict mode - final threshold: {dynamic_threshold:.3f}")
            
            # Log similarity analysis for debugging
            if len(similarities) > 0:
                second_highest = np.partition(similarities, -2)[-2] if len(similarities) > 1 else 0.0
                mean_similarity = np.mean(similarities)
                std_similarity = np.std(similarities)
                
                self.logger.debug(f"Similarities - Max: {max_similarity:.4f}, 2nd: {second_highest:.4f}, "
                                f"Mean: {mean_similarity:.4f}, Std: {std_similarity:.4f}, "
                                f"Threshold: {dynamic_threshold:.4f}")
                
                # Additional validation for few people in database
                if unique_people <= 2:
                    # Very strict validation for databases with few people
                    if max_similarity < 0.6:
                        self.logger.info(f"Insufficient similarity ({max_similarity:.3f}) - REJECTED to prevent false positive")
                        return None, max_similarity
                    
                    # Additional check: ensure similarity is not in ambiguous range
                    min_cross_sim = self._calculate_minimum_cross_person_similarity()
                    if min_cross_sim and abs(max_similarity - min_cross_sim) < 0.03:
                        self.logger.warning(f"Similarity too close to cross-person range - REJECTED for safety")
                        return None, max_similarity
            
            if max_similarity >= dynamic_threshold:
                best_match_idx = np.argmax(similarities)
                person_id = self.person_ids[best_match_idx]
                
                # Get person info
                person_info = self.db.get_person_by_id(person_id)
                
                # Additional validation: check if similarity is significantly higher than others
                if len(similarities) > 1:
                    second_highest = np.partition(similarities, -2)[-2]
                    confidence_gap = max_similarity - second_highest
                    
                    # If gap is too small, it might be ambiguous
                    if confidence_gap < 0.05 and unique_people > 1:
                        self.logger.warning(f"Ambiguous match for {person_info['name']}: "
                                          f"gap={confidence_gap:.4f}, consider reviewing threshold")
                
                # Final confidence check
                confidence_level = "HIGH" if max_similarity > 0.9 else "MEDIUM" if max_similarity > 0.8 else "LOW"
                self.logger.info(f"Recognition: {person_info['name']} (confidence: {max_similarity:.3f} - {confidence_level})")
                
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
                    
                    # Determine confidence level for display
                    if confidence >= 0.9:
                        conf_level = "HIGH"
                        conf_color = (0, 255, 0)  # Green
                    elif confidence >= 0.8:
                        conf_level = "MED"
                        conf_color = (0, 255, 255)  # Yellow
                    else:
                        conf_level = "LOW"
                        conf_color = (0, 165, 255)  # Orange
                    
                    # Draw bounding box with confidence-based color
                    if marked:
                        color = conf_color
                        label = f"{person_name} - HADIR ({confidence:.3f}-{conf_level})"
                    else:
                        color = self.config.box_colors['known_cooldown']
                        label = f"{person_name} - Cooldown ({confidence:.3f}-{conf_level})"
                    
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.6, color, 2)
                    
                    # Add warning for low confidence
                    if confidence < 0.85:
                        warning_label = "⚠️ Low Confidence"
                        cv2.putText(frame, warning_label, (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.5, (0, 0, 255), 1)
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
            
            # Statistics and Mode
            stats = self.db.get_statistics()
            
            if self.ultra_strict:
                mode_indicator = "ULTRA-STRICT"
                mode_color = (0, 0, 255)  # Red for ultra strict
            elif self.strict_mode:
                mode_indicator = "STRICT"
                mode_color = (0, 255, 0)  # Green for strict
            else:
                mode_indicator = "NORMAL"
                mode_color = (255, 255, 0)  # Yellow for normal
            
            stats_text = f"People: {stats['total_people']} | Today: {stats['today_attendance']} | Mode: {mode_indicator}"
            cv2.putText(frame, stats_text, (10, height-35), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, mode_color, 1)
            
            # Controls
            controls_text = "Q=Quit, A=Add Person, T=Strict Mode, U=Ultra Strict, R=Reload, P=Pause"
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
                elif key == ord('a') or key == ord('A'):
                    # Add person from unknown faces
                    if self.face_tracker.trackers:
                        # Find the most recent tracker with enough frames
                        best_tracker = None
                        max_frames = 0
                        
                        for tid, tracker_data in self.face_tracker.trackers.items():
                            frames_count = len(tracker_data.get('frames', []))
                            if frames_count > max_frames:
                                max_frames = frames_count
                                best_tracker = tid
                        
                        if best_tracker is not None and max_frames >= 3:
                            self.add_person_from_unknown(best_tracker)
                        else:
                            print("⚠️  No suitable unknown faces found. Wait for face collection.")
                    else:
                        print("⚠️  No unknown faces being tracked.")
                elif key == ord('t') or key == ord('T'):
                    # Toggle strict mode
                    self.strict_mode = not self.strict_mode
                    if not self.strict_mode:
                        self.ultra_strict = False  # Turn off ultra strict if turning off strict
                    mode_status = "ENABLED" if self.strict_mode else "DISABLED"
                    self.logger.info(f"🔒 Strict mode {mode_status}")
                    print(f"🔒 Strict mode {mode_status} - {'Higher accuracy, fewer false positives' if self.strict_mode else 'Normal mode'}")
                elif key == ord('u') or key == ord('U'):
                    # Toggle ultra strict mode
                    if self.strict_mode:
                        self.ultra_strict = not self.ultra_strict
                        mode_status = "ENABLED" if self.ultra_strict else "DISABLED"
                        self.logger.info(f"🛡️  ULTRA Strict mode {mode_status}")
                        print(f"🛡️  ULTRA Strict mode {mode_status} - {'Maximum accuracy, minimum false positives (0.95+ threshold)' if self.ultra_strict else 'Back to normal strict mode'}")
                    else:
                        print("⚠️  Enable Strict mode first (press T) before Ultra Strict")
            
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
    
    def add_person_from_unknown(self, tracker_id: int) -> bool:
        """Add a new person from unknown face tracker"""
        try:
            if tracker_id not in self.face_tracker.trackers:
                return False
            
            # Get frames from tracker
            frames = self.face_tracker.get_tracker_frames(tracker_id)
            if not frames:
                return False
            
            # Pause video processing temporarily
            print("\n" + "="*50)
            print("📝 ADD NEW PERSON")
            print("="*50)
            
            # Get person name from user
            person_name = input("Enter person name: ").strip()
            if not person_name:
                print("❌ Name cannot be empty!")
                return False
            
            # Add person to database
            person_id = self.db.add_person(
                name=person_name,
                role="member",  # default role
                notes=f"Added from unknown face tracker {tracker_id}"
            )
            
            # Add all face embeddings
            embeddings_added = 0
            for i, face_img in enumerate(frames):
                embedding = self.extract_face_embedding(face_img)
                if len(embedding) > 0:
                    self.db.add_face_embedding(person_id, embedding)
                    embeddings_added += 1
            
            # Save sample images
            person_dir = Path("data/known_faces") / person_name
            person_dir.mkdir(parents=True, exist_ok=True)
            
            for i, face_img in enumerate(frames[:5]):  # Save first 5 frames as samples
                img_path = person_dir / f"sample_{i+1}.jpg"
                cv2.imwrite(str(img_path), face_img)
            
            # Reload face database
            self.reload_face_database()
            
            print(f"✅ Person added successfully!")
            print(f"   Name: {person_name}")
            print(f"   ID: {person_id}")
            print(f"   Embeddings: {embeddings_added}")
            print(f"   Sample images saved to: {person_dir}")
            print("="*50)
            
            return True
            
        except Exception as e:
            log_error(e, f"add_person_from_unknown for tracker {tracker_id}")
            print(f"❌ Failed to add person: {e}")
            return False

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
    print("   A - Add new person from unknown face")
    print("   T - Toggle strict mode (0.9+ threshold)")
    print("   U - Toggle ultra strict mode (0.95+ threshold)")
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