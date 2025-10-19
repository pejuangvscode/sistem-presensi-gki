#!/usr/bin/env python3
"""
Face Capture Tool
Tool untuk capture wajah dari kamera untuk registrasi
"""

import cv2
import os
import sys
from pathlib import Path
from datetime import datetime

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.face_detection import FaceDetectorFactory


class FaceCaptureTool:
    """Tool untuk capture wajah"""
    
    def __init__(self):
        self.face_detector = FaceDetectorFactory.create_detector('haar', min_face_size=50)
        print("✅ Face capture tool initialized")
    
    def capture_faces(self, person_name, num_images=15):
        """Capture wajah dari kamera"""
        
        # Buat folder untuk person
        person_dir = Path(f"data/known_faces/{person_name.lower()}")
        person_dir.mkdir(exist_ok=True)
        
        print(f"📸 Face Capture for {person_name}")
        print(f"📂 Saving to: {person_dir}")
        print(f"🎯 Target: {num_images} images")
        print("\n📋 Instructions:")
        print("   - Look directly at camera")
        print("   - Move your head slightly for different angles")
        print("   - Press SPACE when face is detected to capture")
        print("   - Press Q to quit")
        print("   - Press C to clear current captures and restart")
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return False
        
        captured_count = 0
        
        while captured_count < num_images:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame")
                break
            
            # Detect faces
            faces = self.face_detector.detect(frame)
            
            # Draw face rectangles and info
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"Face detected - Press SPACE to capture", 
                           (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Show status
            status_text = f"Captured: {captured_count}/{num_images} | Faces detected: {len(faces)}"
            cv2.putText(frame, status_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, status_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
            
            cv2.imshow(f'Face Capture - {person_name}', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("❌ Capture cancelled by user")
                break
            elif key == ord('c'):
                # Clear current captures
                for img_file in person_dir.glob("*.jpg"):
                    img_file.unlink()
                captured_count = 0
                print("🗑️  Cleared all captures, starting over")
            elif key == ord(' '):  # Space key
                if len(faces) > 0:
                    # Save image
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"face_{captured_count+1:03d}_{timestamp}.jpg"
                    filepath = person_dir / filename
                    
                    cv2.imwrite(str(filepath), frame)
                    captured_count += 1
                    
                    print(f"📸 Captured {captured_count}/{num_images}: {filename}")
                    
                    if captured_count >= num_images:
                        print(f"🎉 Successfully captured {num_images} images!")
                        break
                else:
                    print("⚠️  No face detected, please position your face in frame")
        
        cap.release()
        cv2.destroyAllWindows()
        
        return captured_count >= num_images


def main():
    """Main function"""
    if len(sys.argv) != 2:
        print("Usage: python face_capture.py <person_name>")
        print("Example: python face_capture.py Teo")
        return
    
    person_name = sys.argv[1]
    
    print("📸 FACE CAPTURE TOOL")
    print("="*40)
    print(f"Person: {person_name}")
    
    try:
        capturer = FaceCaptureTool()
        success = capturer.capture_faces(person_name, 15)
        
        if success:
            print(f"\n✅ Face capture completed for {person_name}")
            print("📋 Next steps:")
            print(f"   1. Run: python manage_db.py add-faces \"{person_name}\" \"data/known_faces/{person_name.lower()}\"")
            print("   2. Test recognition with: python debug_recognition.py")
        else:
            print(f"\n❌ Face capture incomplete for {person_name}")
    
    except KeyboardInterrupt:
        print("\n👋 Capture interrupted")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()