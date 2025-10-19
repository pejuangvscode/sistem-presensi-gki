"""
Advanced Face Detection
Provides multiple face detection methods including MTCNN, RetinaFace, and Haar Cascade.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Union
import logging
from abc import ABC, abstractmethod

# Optional imports for advanced detectors
try:
    from mtcnn import MTCNN
    MTCNN_AVAILABLE = True
except ImportError:
    MTCNN_AVAILABLE = False
    print("⚠️  MTCNN not available. Install with: pip install mtcnn")

try:
    from facenet_pytorch import MTCNN as PyTorchMTCNN
    PYTORCH_MTCNN_AVAILABLE = True
except ImportError:
    PYTORCH_MTCNN_AVAILABLE = False
    print("⚠️  PyTorch MTCNN not available. Install with: pip install facenet-pytorch")


class BaseFaceDetector(ABC):
    """Abstract base class for face detectors"""
    
    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in frame
        
        Args:
            frame: Input image as numpy array (BGR format)
            
        Returns:
            List of bounding boxes as (x, y, w, h)
        """
        pass
    
    @abstractmethod
    def detect_with_confidence(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect faces with confidence scores
        
        Args:
            frame: Input image as numpy array (BGR format)
            
        Returns:
            List of (x, y, w, h, confidence) tuples
        """
        pass


class HaarCascadeDetector(BaseFaceDetector):
    """OpenCV Haar Cascade face detector"""
    
    def __init__(self, min_face_size: int = 20, scale_factor: float = 1.05, 
                 min_neighbors: int = 3):
        self.min_face_size = min_face_size
        self.scale_factor = scale_factor  # Smaller scale factor for better detection
        self.min_neighbors = min_neighbors  # Lower threshold for more sensitivity
        
        # Load cascade classifier
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            raise RuntimeError("Failed to load Haar cascade classifier")
        
        print("✓ Haar Cascade detector initialized")
    
    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using Haar cascade"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_face_size, self.min_face_size),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return [tuple(face) for face in faces]
    
    def detect_with_confidence(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """Detect faces with confidence (Haar cascade doesn't provide confidence)"""
        faces = self.detect(frame)
        # Return confidence of 1.0 for all detections (Haar doesn't provide real confidence)
        return [(x, y, w, h, 1.0) for x, y, w, h in faces]


class MTCNNDetector(BaseFaceDetector):
    """MTCNN face detector (more accurate but slower)"""
    
    def __init__(self, min_face_size: int = 40, thresholds: List[float] = None,
                 scale_factor: float = 0.709):
        if not MTCNN_AVAILABLE:
            raise ImportError("MTCNN not available. Install with: pip install mtcnn")
        
        self.min_face_size = min_face_size
        self.thresholds = thresholds or [0.6, 0.7, 0.7]  # P-Net, R-Net, O-Net
        
        # Initialize MTCNN
        self.detector = MTCNN(
            min_face_size=min_face_size,
            thresholds=self.thresholds,
            scale_factor=scale_factor
        )
        
        print("✓ MTCNN detector initialized")
    
    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using MTCNN"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        result = self.detector.detect_faces(rgb_frame)
        
        faces = []
        for face_data in result:
            bbox = face_data['box']
            x, y, w, h = bbox
            
            # Ensure positive coordinates
            x = max(0, x)
            y = max(0, y)
            
            faces.append((x, y, w, h))
        
        return faces
    
    def detect_with_confidence(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """Detect faces with confidence using MTCNN"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        result = self.detector.detect_faces(rgb_frame)
        
        faces_with_conf = []
        for face_data in result:
            bbox = face_data['box']
            confidence = face_data['confidence']
            
            x, y, w, h = bbox
            
            # Ensure positive coordinates
            x = max(0, x)
            y = max(0, y)
            
            faces_with_conf.append((x, y, w, h, confidence))
        
        return faces_with_conf


class PyTorchMTCNNDetector(BaseFaceDetector):
    """PyTorch MTCNN face detector (GPU accelerated)"""
    
    def __init__(self, min_face_size: int = 40, thresholds: List[float] = None,
                 device: str = 'cpu'):
        if not PYTORCH_MTCNN_AVAILABLE:
            raise ImportError("PyTorch MTCNN not available. Install with: pip install facenet-pytorch")
        
        self.min_face_size = min_face_size
        self.thresholds = thresholds or [0.6, 0.7, 0.7]
        
        # Initialize PyTorch MTCNN
        self.detector = PyTorchMTCNN(
            min_face_size=min_face_size,
            thresholds=self.thresholds,
            device=device
        )
        
        print(f"✓ PyTorch MTCNN detector initialized on {device}")
    
    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using PyTorch MTCNN"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        boxes, probs = self.detector.detect(rgb_frame)
        
        faces = []
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = box.astype(int)
                
                # Convert to (x, y, w, h) format
                x = max(0, x1)
                y = max(0, y1)
                w = x2 - x1
                h = y2 - y1
                
                faces.append((x, y, w, h))
        
        return faces
    
    def detect_with_confidence(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """Detect faces with confidence using PyTorch MTCNN"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        boxes, probs = self.detector.detect(rgb_frame)
        
        faces_with_conf = []
        if boxes is not None and probs is not None:
            for box, prob in zip(boxes, probs):
                x1, y1, x2, y2 = box.astype(int)
                confidence = float(prob)
                
                # Convert to (x, y, w, h) format
                x = max(0, x1)
                y = max(0, y1)
                w = x2 - x1
                h = y2 - y1
                
                faces_with_conf.append((x, y, w, h, confidence))
        
        return faces_with_conf


class FaceDetectorFactory:
    """Factory class to create face detectors"""
    
    @staticmethod
    def create_detector(detector_type: str, **kwargs) -> BaseFaceDetector:
        """
        Create face detector instance
        
        Args:
            detector_type: Type of detector ('haar', 'mtcnn', 'pytorch_mtcnn')
            **kwargs: Additional arguments for detector
            
        Returns:
            Face detector instance
        """
        detector_type = detector_type.lower()
        
        if detector_type == 'haar':
            return HaarCascadeDetector(**kwargs)
        
        elif detector_type == 'mtcnn':
            if not MTCNN_AVAILABLE:
                print("⚠️  MTCNN not available, falling back to Haar Cascade")
                return HaarCascadeDetector(**kwargs)
            return MTCNNDetector(**kwargs)
        
        elif detector_type == 'pytorch_mtcnn':
            if not PYTORCH_MTCNN_AVAILABLE:
                print("⚠️  PyTorch MTCNN not available, falling back to MTCNN")
                if MTCNN_AVAILABLE:
                    return MTCNNDetector(**kwargs)
                else:
                    print("⚠️  MTCNN also not available, falling back to Haar Cascade")
                    return HaarCascadeDetector(**kwargs)
            return PyTorchMTCNNDetector(**kwargs)
        
        else:
            raise ValueError(f"Unknown detector type: {detector_type}")
    
    @staticmethod
    def get_available_detectors() -> List[str]:
        """Get list of available detector types"""
        detectors = ['haar']
        
        if MTCNN_AVAILABLE:
            detectors.append('mtcnn')
        
        if PYTORCH_MTCNN_AVAILABLE:
            detectors.append('pytorch_mtcnn')
        
        return detectors


def benchmark_detectors(test_image_path: str, iterations: int = 10) -> None:
    """
    Benchmark different face detectors
    
    Args:
        test_image_path: Path to test image
        iterations: Number of iterations for timing
    """
    import time
    
    # Load test image
    frame = cv2.imread(test_image_path)
    if frame is None:
        print(f"❌ Could not load test image: {test_image_path}")
        return
    
    available_detectors = FaceDetectorFactory.get_available_detectors()
    
    print(f"\n🔍 Benchmarking face detectors on {test_image_path}")
    print(f"Image size: {frame.shape}")
    print(f"Iterations: {iterations}")
    print("=" * 60)
    
    for detector_type in available_detectors:
        try:
            # Create detector
            detector = FaceDetectorFactory.create_detector(detector_type)
            
            # Warm up
            detector.detect(frame)
            
            # Time detection
            start_time = time.time()
            for _ in range(iterations):
                faces = detector.detect_with_confidence(frame)
            end_time = time.time()
            
            avg_time = (end_time - start_time) / iterations
            fps = 1.0 / avg_time if avg_time > 0 else float('inf')
            
            print(f"{detector_type.upper():15} | {len(faces):2} faces | "
                  f"{avg_time*1000:6.2f}ms | {fps:5.1f} FPS")
            
        except Exception as e:
            print(f"{detector_type.upper():15} | ERROR: {e}")
    
    print("=" * 60)


if __name__ == "__main__":
    # Test face detectors
    print("Testing face detectors...")
    
    # Show available detectors
    available = FaceDetectorFactory.get_available_detectors()
    print(f"Available detectors: {available}")
    
    # Test with webcam if available
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print("\nTesting with webcam frame...")
                
                for detector_type in available:
                    try:
                        detector = FaceDetectorFactory.create_detector(detector_type)
                        faces = detector.detect_with_confidence(frame)
                        print(f"{detector_type}: {len(faces)} faces detected")
                    except Exception as e:
                        print(f"{detector_type}: Error - {e}")
            
            cap.release()
        else:
            print("⚠️  Webcam not available for testing")
            
    except Exception as e:
        print(f"❌ Error testing with webcam: {e}")
    
    cv2.destroyAllWindows()