"""
Database Management Tool
Command-line tool for managing the attendance database.
"""

import argparse
import sys
import os
from pathlib import Path
import cv2
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

try:
    from src.config import get_config
    from src.database import AttendanceDatabase
    from src.models import create_mobilefacenet
    from src.face_detection import FaceDetectorFactory
    import torch
    from torchvision import transforms
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Make sure all dependencies are installed: pip install -r requirements.txt")
    sys.exit(1)


class DatabaseManager:
    """Database management utility"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = get_config(config_path)
        self.db = AttendanceDatabase(self.config.database_path)
        
        # Initialize face model for embedding extraction
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.face_model = None
        self.face_detector = None
        self.transform = None
        
        print(f"✓ Database manager initialized")
        print(f"  Database: {self.config.database_path}")
    
    def _init_face_processing(self) -> None:
        """Initialize face processing components (lazy loading)"""
        if self.face_model is None:
            print("🔧 Initializing face processing...")
            
            # Load face model
            self.face_model = create_mobilefacenet(
                embedding_size=self.config.embedding_size,
                pretrained=self.config.model_path,
                device=str(self.device)
            )
            self.face_model.eval()
            
            # Initialize face detector with more sensitive parameters
            self.face_detector = FaceDetectorFactory.create_detector('haar', min_face_size=20)
            
            # Image preprocessing
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((112, 112)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            
            print("✓ Face processing initialized")
    
    def _preprocess_face_advanced(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """Advanced face preprocessing (SAME as main.py for consistency)"""
        try:
            if face_img.size == 0:
                return None
            
            # Ensure minimum face size
            if face_img.shape[0] < 40 or face_img.shape[1] < 40:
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
            print(f"Error in preprocessing: {e}")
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
            print(f"Illumination normalization failed: {e}")
            return face_img
    
    def add_person(self, name: str, email: str = None, phone: str = None,
                   department: str = None, position: str = None) -> int:
        """Add a new person to the database"""
        try:
            person_id = self.db.add_person(name, email, phone, department, position)
            print(f"✅ Added person: {name} (ID: {person_id})")
            return person_id
        except Exception as e:
            print(f"❌ Failed to add person: {e}")
            return None
    
    def list_people(self) -> None:
        """List all people in the database"""
        try:
            # Get all active people with their embedding counts
            with self.db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT p.*, COUNT(f.id) as embedding_count
                    FROM people p
                    LEFT JOIN face_embeddings f ON p.id = f.person_id
                    WHERE p.active = 1
                    GROUP BY p.id
                    ORDER BY p.name
                ''')
                
                people = [dict(row) for row in cursor.fetchall()]
            
            if not people:
                print("📭 No people found in database")
                return
            
            print(f"\n👥 People in Database ({len(people)} total)")
            print("="*80)
            print(f"{'ID':<4} {'Name':<25} {'Department':<15} {'Position':<15} {'Embeddings':<10}")
            print("-"*80)
            
            for person in people:
                print(f"{person['id']:<4} {person['name']:<25} "
                      f"{person['department'] or 'N/A':<15} "
                      f"{person['position'] or 'N/A':<15} "
                      f"{person['embedding_count']:<10}")
            
            print("-"*80)
            
        except Exception as e:
            print(f"❌ Failed to list people: {e}")
    
    def add_face_images(self, person_name: str, image_dir: str) -> None:
        """Add face images for a person"""
        try:
            # Get person info
            person_info = self.db.get_person_by_name(person_name)
            if not person_info:
                print(f"❌ Person not found: {person_name}")
                return
            
            person_id = person_info['id']
            
            # Initialize face processing
            self._init_face_processing()
            
            # Get image files
            image_dir = Path(image_dir)
            if not image_dir.exists():
                print(f"❌ Directory not found: {image_dir}")
                return
            
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            image_files = []
            
            for ext in image_extensions:
                image_files.extend(image_dir.glob(f'*{ext}'))
                image_files.extend(image_dir.glob(f'*{ext.upper()}'))
            
            if not image_files:
                print(f"❌ No image files found in: {image_dir}")
                return
            
            print(f"📸 Processing {len(image_files)} images for {person_name}...")
            
            successful_embeddings = 0
            
            for img_path in image_files:
                try:
                    # Load image
                    img = cv2.imread(str(img_path))
                    if img is None:
                        print(f"⚠️  Could not load image: {img_path}")
                        continue
                    
                    # Detect face with preprocessing
                    faces = self.face_detector.detect(img)
                    
                    # If no face detected, try with different preprocessing
                    if len(faces) == 0:
                        # Try with histogram equalization for better contrast
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                        enhanced = clahe.apply(gray)
                        enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
                        faces = self.face_detector.detect(enhanced_bgr)
                    
                    if len(faces) == 0:
                        print(f"⚠️  No face detected in: {img_path.name}")
                        continue
                    
                    if len(faces) > 1:
                        print(f"⚠️  Multiple faces detected in: {img_path.name}, using largest")
                        faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
                    
                    # Extract face ROI
                    x, y, w, h = faces[0]
                    face_img = img[y:y+h, x:x+w]
                    
                    # Apply SAME preprocessing as main.py for consistency
                    processed_face = self._preprocess_face_advanced(face_img)
                    if processed_face is None:
                        print(f"❌ Failed to preprocess: {img_path.name}")
                        continue
                    
                    # Extract embedding
                    face_tensor = self.transform(processed_face).unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        embedding = self.face_model.get_embedding(face_tensor, normalize=True)
                    
                    embedding_np = embedding.cpu().numpy().flatten()
                    
                    # Save to database
                    self.db.add_face_embedding(
                        person_id=person_id,
                        embedding=embedding_np,
                        model_version='mobilefacenet_v1',
                        confidence=1.0
                    )
                    
                    successful_embeddings += 1
                    print(f"✅ Processed: {img_path.name}")
                    
                except Exception as e:
                    print(f"❌ Failed to process {img_path.name}: {e}")
                    continue
            
            print(f"\n✅ Successfully added {successful_embeddings} face embeddings for {person_name}")
            
        except Exception as e:
            print(f"❌ Failed to add face images: {e}")
    
    def show_statistics(self) -> None:
        """Show database statistics"""
        try:
            stats = self.db.get_statistics()
            
            print("\n📊 Database Statistics")
            print("="*40)
            print(f"Total People: {stats['total_people']}")
            print(f"Total Embeddings: {stats['total_embeddings']}")
            print(f"Today's Attendance: {stats['today_attendance']}")
            print(f"Week Attendance: {stats['week_attendance']}")
            print(f"Unprocessed Unknown: {stats['unprocessed_unknown']}")
            print("="*40)
            
        except Exception as e:
            print(f"❌ Failed to get statistics: {e}")
    
    def show_attendance(self, days: int = 7, person_name: str = None) -> None:
        """Show attendance records"""
        try:
            start_date = datetime.now() - timedelta(days=days)
            
            person_id = None
            if person_name:
                person_info = self.db.get_person_by_name(person_name)
                if not person_info:
                    print(f"❌ Person not found: {person_name}")
                    return
                person_id = person_info['id']
            
            records = self.db.get_attendance_records(start_date=start_date, person_id=person_id)
            
            if not records:
                filter_text = f" for {person_name}" if person_name else ""
                print(f"📭 No attendance records found{filter_text} in the last {days} days")
                return
            
            title = f"Attendance Records (Last {days} days)"
            if person_name:
                title += f" - {person_name}"
            
            print(f"\n📅 {title}")
            print("="*80)
            print(f"{'Date':<12} {'Time':<8} {'Name':<25} {'Confidence':<10} {'Department':<15}")
            print("-"*80)
            
            for record in records:
                timestamp = datetime.fromisoformat(record['timestamp'])
                date_str = timestamp.strftime('%Y-%m-%d')
                time_str = timestamp.strftime('%H:%M:%S')
                
                print(f"{date_str:<12} {time_str:<8} {record['name']:<25} "
                      f"{record['confidence']:<10.3f} {record['department'] or 'N/A':<15}")
            
            print("-"*80)
            print(f"Total records: {len(records)}")
            
        except Exception as e:
            print(f"❌ Failed to show attendance: {e}")
    
    def export_attendance(self, output_file: str, days: int = 30) -> None:
        """Export attendance records to CSV"""
        try:
            start_date = datetime.now() - timedelta(days=days)
            
            success = self.db.export_attendance_csv(
                filepath=output_file,
                start_date=start_date
            )
            
            if success:
                print(f"✅ Attendance exported to: {output_file}")
            else:
                print(f"❌ Failed to export attendance")
                
        except Exception as e:
            print(f"❌ Export failed: {e}")
    
    def backup_database(self, backup_file: str = None) -> None:
        """Backup database"""
        try:
            if backup_file is None:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                backup_file = f"backup_attendance_{timestamp}.db"
            
            success = self.db.backup_database(backup_file)
            
            if success:
                print(f"✅ Database backed up to: {backup_file}")
            else:
                print(f"❌ Backup failed")
                
        except Exception as e:
            print(f"❌ Backup failed: {e}")
    
    def list_unknown_faces(self) -> None:
        """List unprocessed unknown faces"""
        try:
            unknown_faces = self.db.get_unknown_faces(processed=False)
            
            if not unknown_faces:
                print("📭 No unprocessed unknown faces found")
                return
            
            print(f"\n👤 Unknown Faces ({len(unknown_faces)} total)")
            print("="*80)
            print(f"{'ID':<6} {'Timestamp':<20} {'Images':<8} {'Status':<12}")
            print("-"*80)
            
            for face in unknown_faces:
                timestamp = datetime.fromisoformat(face['timestamp'])
                timestamp_str = timestamp.strftime('%Y-%m-%d %H:%M:%S')
                num_images = len(face['image_paths'])
                
                print(f"{face['id']:<6} {timestamp_str:<20} {num_images:<8} {'Unprocessed':<12}")
            
            print("-"*80)
            
        except Exception as e:
            print(f"❌ Failed to list unknown faces: {e}")
    
    def delete_person(self, person_name: str) -> None:
        """Delete (deactivate) a person"""
        try:
            person_info = self.db.get_person_by_name(person_name)
            if not person_info:
                print(f"❌ Person not found: {person_name}")
                return
            
            # Confirm deletion
            confirm = input(f"Are you sure you want to delete {person_name}? (y/N): ")
            if confirm.lower() != 'y':
                print("❌ Deletion cancelled")
                return
            
            success = self.db.deactivate_person(person_info['id'])
            
            if success:
                print(f"✅ Person deactivated: {person_name}")
            else:
                print(f"❌ Failed to deactivate person")
                
        except Exception as e:
            print(f"❌ Failed to delete person: {e}")


def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(description='Database Management Tool for GKI Attendance System')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Configuration file path')
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Add person command
    add_parser = subparsers.add_parser('add-person', help='Add a new person')
    add_parser.add_argument('name', help='Person name')
    add_parser.add_argument('--email', help='Email address')
    add_parser.add_argument('--phone', help='Phone number')
    add_parser.add_argument('--department', help='Department')
    add_parser.add_argument('--position', help='Position/role')
    
    # Add face images command
    face_parser = subparsers.add_parser('add-faces', help='Add face images for a person')
    face_parser.add_argument('name', help='Person name')
    face_parser.add_argument('image_dir', help='Directory containing face images')
    
    # List people command
    subparsers.add_parser('list-people', help='List all people')
    
    # Statistics command
    subparsers.add_parser('stats', help='Show database statistics')
    
    # Attendance command
    attendance_parser = subparsers.add_parser('attendance', help='Show attendance records')
    attendance_parser.add_argument('--days', type=int, default=7,
                                  help='Number of days to show (default: 7)')
    attendance_parser.add_argument('--person', help='Filter by person name')
    
    # Export command
    export_parser = subparsers.add_parser('export', help='Export attendance to CSV')
    export_parser.add_argument('output_file', help='Output CSV file path')
    export_parser.add_argument('--days', type=int, default=30,
                              help='Number of days to export (default: 30)')
    
    # Backup command
    backup_parser = subparsers.add_parser('backup', help='Backup database')
    backup_parser.add_argument('--output', help='Backup file path (optional)')
    
    # Unknown faces command
    subparsers.add_parser('unknown', help='List unknown faces')
    
    # Delete person command
    delete_parser = subparsers.add_parser('delete-person', help='Delete (deactivate) a person')
    delete_parser.add_argument('name', help='Person name to delete')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize database manager
    try:
        db_manager = DatabaseManager(args.config)
    except Exception as e:
        print(f"❌ Failed to initialize database manager: {e}")
        return
    
    # Execute command
    try:
        if args.command == 'add-person':
            db_manager.add_person(args.name, args.email, args.phone, 
                                args.department, args.position)
        
        elif args.command == 'add-faces':
            db_manager.add_face_images(args.name, args.image_dir)
        
        elif args.command == 'list-people':
            db_manager.list_people()
        
        elif args.command == 'stats':
            db_manager.show_statistics()
        
        elif args.command == 'attendance':
            db_manager.show_attendance(args.days, args.person)
        
        elif args.command == 'export':
            db_manager.export_attendance(args.output_file, args.days)
        
        elif args.command == 'backup':
            db_manager.backup_database(args.output)
        
        elif args.command == 'unknown':
            db_manager.list_unknown_faces()
        
        elif args.command == 'delete-person':
            db_manager.delete_person(args.name)
        
        else:
            print(f"❌ Unknown command: {args.command}")
    
    except KeyboardInterrupt:
        print("\n👋 Interrupted by user")
    except Exception as e:
        print(f"❌ Command failed: {e}")


if __name__ == "__main__":
    main()