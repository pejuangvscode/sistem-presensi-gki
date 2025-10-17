"""
Database Management System
Manages face embeddings and attendance records using SQLite database.
"""

import sqlite3
import json
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
import logging
from contextlib import contextmanager


class AttendanceDatabase:
    """SQLite database manager for attendance system"""
    
    def __init__(self, db_path: str = "data/attendance.db"):
        self.db_path = db_path
        
        # Create directory if it doesn't exist
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        self._init_database()
        
        print(f"✓ Database initialized: {db_path}")
    
    @contextmanager
    def get_connection(self):
        """Context manager for database connections"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Enable dict-like access
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()
    
    def _init_database(self) -> None:
        """Initialize database tables"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # People table - stores person information
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS people (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    email TEXT,
                    phone TEXT,
                    department TEXT,
                    position TEXT,
                    active BOOLEAN DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Face embeddings table - stores face vectors
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS face_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_size INTEGER NOT NULL,
                    model_version TEXT DEFAULT 'mobilefacenet_v1',
                    confidence REAL DEFAULT 1.0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (person_id) REFERENCES people (id) ON DELETE CASCADE
                )
            ''')
            
            # Attendance records table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    confidence REAL NOT NULL,
                    detection_method TEXT DEFAULT 'mobilefacenet',
                    location TEXT DEFAULT 'main_entrance',
                    image_path TEXT,
                    notes TEXT,
                    FOREIGN KEY (person_id) REFERENCES people (id)
                )
            ''')
            
            # Unknown faces table - stores unrecognized faces for training
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS unknown_faces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_paths TEXT NOT NULL,  -- JSON array of image paths
                    embedding BLOB,
                    embedding_size INTEGER,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    processed BOOLEAN DEFAULT 0,
                    notes TEXT
                )
            ''')
            
            # Create indexes for better performance
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_attendance_person_id ON attendance (person_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_attendance_timestamp ON attendance (timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_face_embeddings_person_id ON face_embeddings (person_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_people_name ON people (name)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_unknown_processed ON unknown_faces (processed)')
    
    def add_person(self, name: str, email: str = None, phone: str = None,
                   department: str = None, position: str = None) -> int:
        """
        Add a new person to the database
        
        Args:
            name: Person's name
            email: Email address
            phone: Phone number
            department: Department/division
            position: Position/role
            
        Returns:
            Person ID
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO people (name, email, phone, department, position, updated_at)
                VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ''', (name, email, phone, department, position))
            
            person_id = cursor.lastrowid
            print(f"✓ Added person: {name} (ID: {person_id})")
            return person_id
    
    def get_person_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        """Get person information by name"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM people WHERE name = ? AND active = 1', (name,))
            row = cursor.fetchone()
            
            if row:
                return dict(row)
            return None
    
    def get_person_by_id(self, person_id: int) -> Optional[Dict[str, Any]]:
        """Get person information by ID"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM people WHERE id = ? AND active = 1', (person_id,))
            row = cursor.fetchone()
            
            if row:
                return dict(row)
            return None
    
    def update_person(self, person_id: int, **kwargs) -> bool:
        """Update person information"""
        if not kwargs:
            return False
        
        # Add updated_at timestamp
        kwargs['updated_at'] = datetime.now().isoformat()
        
        # Build query
        set_clause = ', '.join([f"{key} = ?" for key in kwargs.keys()])
        values = list(kwargs.values()) + [person_id]
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute(f'UPDATE people SET {set_clause} WHERE id = ?', values)
            return cursor.rowcount > 0
    
    def deactivate_person(self, person_id: int) -> bool:
        """Deactivate a person (soft delete)"""
        return self.update_person(person_id, active=False)
    
    def add_face_embedding(self, person_id: int, embedding: np.ndarray,
                          model_version: str = 'mobilefacenet_v1',
                          confidence: float = 1.0) -> int:
        """
        Add face embedding for a person
        
        Args:
            person_id: Person ID
            embedding: Face embedding vector
            model_version: Model version used to generate embedding
            confidence: Confidence score
            
        Returns:
            Embedding ID
        """
        # Convert numpy array to bytes
        embedding_bytes = embedding.tobytes()
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO face_embeddings 
                (person_id, embedding, embedding_size, model_version, confidence)
                VALUES (?, ?, ?, ?, ?)
            ''', (person_id, embedding_bytes, len(embedding), model_version, confidence))
            
            embedding_id = cursor.lastrowid
            print(f"✓ Added face embedding for person {person_id} (Embedding ID: {embedding_id})")
            return embedding_id
    
    def get_face_embeddings(self, person_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Get face embeddings
        
        Args:
            person_id: Optional person ID to filter by
            
        Returns:
            List of embedding records with numpy arrays
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            if person_id:
                cursor.execute('SELECT * FROM face_embeddings WHERE person_id = ?', (person_id,))
            else:
                cursor.execute('SELECT * FROM face_embeddings')
            
            embeddings = []
            for row in cursor.fetchall():
                row_dict = dict(row)
                
                # Convert bytes back to numpy array
                embedding_bytes = row_dict['embedding']
                embedding_size = row_dict['embedding_size']
                embedding = np.frombuffer(embedding_bytes, dtype=np.float32)
                
                row_dict['embedding'] = embedding
                embeddings.append(row_dict)
            
            return embeddings
    
    def get_all_embeddings_matrix(self) -> Tuple[np.ndarray, List[int]]:
        """
        Get all embeddings as a matrix for efficient similarity computation
        
        Returns:
            Tuple of (embeddings_matrix, person_ids)
        """
        embeddings = self.get_face_embeddings()
        
        if not embeddings:
            return np.array([]), []
        
        embedding_matrix = np.array([emb['embedding'] for emb in embeddings])
        person_ids = [emb['person_id'] for emb in embeddings]
        
        return embedding_matrix, person_ids
    
    def mark_attendance(self, person_id: int, confidence: float,
                       detection_method: str = 'mobilefacenet',
                       location: str = 'main_entrance',
                       image_path: str = None, notes: str = None) -> int:
        """
        Mark attendance for a person
        
        Args:
            person_id: Person ID
            confidence: Recognition confidence
            detection_method: Method used for detection
            location: Location where detected
            image_path: Path to captured image
            notes: Additional notes
            
        Returns:
            Attendance record ID
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO attendance 
                (person_id, confidence, detection_method, location, image_path, notes)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (person_id, confidence, detection_method, location, image_path, notes))
            
            attendance_id = cursor.lastrowid
            return attendance_id
    
    def get_attendance_records(self, start_date: datetime = None,
                              end_date: datetime = None,
                              person_id: int = None) -> List[Dict[str, Any]]:
        """
        Get attendance records
        
        Args:
            start_date: Filter from this date
            end_date: Filter to this date
            person_id: Filter by person ID
            
        Returns:
            List of attendance records with person info
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            query = '''
                SELECT a.*, p.name, p.department, p.position
                FROM attendance a
                JOIN people p ON a.person_id = p.id
                WHERE 1=1
            '''
            params = []
            
            if start_date:
                query += ' AND a.timestamp >= ?'
                params.append(start_date.isoformat())
            
            if end_date:
                query += ' AND a.timestamp <= ?'
                params.append(end_date.isoformat())
            
            if person_id:
                query += ' AND a.person_id = ?'
                params.append(person_id)
            
            query += ' ORDER BY a.timestamp DESC'
            
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
    
    def get_daily_attendance(self, date: datetime = None) -> List[Dict[str, Any]]:
        """Get attendance for a specific day"""
        if date is None:
            date = datetime.now()
        
        start_date = date.replace(hour=0, minute=0, second=0, microsecond=0)
        end_date = start_date + timedelta(days=1)
        
        return self.get_attendance_records(start_date, end_date)
    
    def check_recent_attendance(self, person_id: int, minutes: int = 60) -> bool:
        """
        Check if person has attended recently
        
        Args:
            person_id: Person ID
            minutes: Check within this many minutes
            
        Returns:
            True if attended recently, False otherwise
        """
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT COUNT(*) FROM attendance 
                WHERE person_id = ? AND timestamp >= ?
            ''', (person_id, cutoff_time.isoformat()))
            
            count = cursor.fetchone()[0]
            return count > 0
    
    def add_unknown_face(self, image_paths: List[str], embedding: np.ndarray = None,
                        notes: str = None) -> int:
        """
        Add unknown face record
        
        Args:
            image_paths: List of image file paths
            embedding: Optional face embedding
            notes: Additional notes
            
        Returns:
            Unknown face record ID
        """
        # Convert image paths to JSON
        paths_json = json.dumps(image_paths)
        
        # Convert embedding to bytes if provided
        embedding_bytes = None
        embedding_size = None
        if embedding is not None:
            embedding_bytes = embedding.tobytes()
            embedding_size = len(embedding)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO unknown_faces (image_paths, embedding, embedding_size, notes)
                VALUES (?, ?, ?, ?)
            ''', (paths_json, embedding_bytes, embedding_size, notes))
            
            unknown_id = cursor.lastrowid
            print(f"✓ Added unknown face record (ID: {unknown_id})")
            return unknown_id
    
    def get_unknown_faces(self, processed: bool = False) -> List[Dict[str, Any]]:
        """Get unknown face records"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM unknown_faces WHERE processed = ?', (processed,))
            
            unknown_faces = []
            for row in cursor.fetchall():
                row_dict = dict(row)
                
                # Parse JSON image paths
                row_dict['image_paths'] = json.loads(row_dict['image_paths'])
                
                # Convert embedding if exists
                if row_dict['embedding']:
                    embedding_bytes = row_dict['embedding']
                    embedding = np.frombuffer(embedding_bytes, dtype=np.float32)
                    row_dict['embedding'] = embedding
                
                unknown_faces.append(row_dict)
            
            return unknown_faces
    
    def mark_unknown_processed(self, unknown_id: int) -> bool:
        """Mark unknown face as processed"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('UPDATE unknown_faces SET processed = 1 WHERE id = ?', (unknown_id,))
            return cursor.rowcount > 0
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            stats = {}
            
            # Count people
            cursor.execute('SELECT COUNT(*) FROM people WHERE active = 1')
            stats['total_people'] = cursor.fetchone()[0]
            
            # Count embeddings
            cursor.execute('SELECT COUNT(*) FROM face_embeddings')
            stats['total_embeddings'] = cursor.fetchone()[0]
            
            # Count today's attendance
            today = datetime.now().date()
            cursor.execute('SELECT COUNT(*) FROM attendance WHERE DATE(timestamp) = ?', (today,))
            stats['today_attendance'] = cursor.fetchone()[0]
            
            # Count unknown faces
            cursor.execute('SELECT COUNT(*) FROM unknown_faces WHERE processed = 0')
            stats['unprocessed_unknown'] = cursor.fetchone()[0]
            
            # Recent attendance (last 7 days)
            week_ago = datetime.now() - timedelta(days=7)
            cursor.execute('SELECT COUNT(*) FROM attendance WHERE timestamp >= ?', 
                          (week_ago.isoformat(),))
            stats['week_attendance'] = cursor.fetchone()[0]
            
            return stats
    
    def export_attendance_csv(self, filepath: str, start_date: datetime = None,
                             end_date: datetime = None) -> bool:
        """Export attendance records to CSV"""
        try:
            import pandas as pd
            
            records = self.get_attendance_records(start_date, end_date)
            
            if records:
                df = pd.DataFrame(records)
                df.to_csv(filepath, index=False)
                print(f"✓ Exported {len(records)} records to {filepath}")
                return True
            else:
                print("⚠️  No records to export")
                return False
                
        except ImportError:
            print("❌ pandas not available. Install with: pip install pandas")
            return False
        except Exception as e:
            print(f"❌ Export failed: {e}")
            return False
    
    def backup_database(self, backup_path: str) -> bool:
        """Create a backup of the database"""
        try:
            import shutil
            
            Path(backup_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.db_path, backup_path)
            
            print(f"✓ Database backed up to: {backup_path}")
            return True
            
        except Exception as e:
            print(f"❌ Backup failed: {e}")
            return False


if __name__ == "__main__":
    # Test database functionality
    print("Testing AttendanceDatabase...")
    
    # Initialize database
    db = AttendanceDatabase("test_attendance.db")
    
    # Add test person
    person_id = db.add_person("John Doe", "john@gki.org", "+62123456789", 
                             "IT", "System Admin")
    
    # Add face embedding (dummy data)
    dummy_embedding = np.random.rand(128).astype(np.float32)
    db.add_face_embedding(person_id, dummy_embedding)
    
    # Mark attendance
    attendance_id = db.mark_attendance(person_id, 0.95, notes="Test attendance")
    
    # Get statistics
    stats = db.get_statistics()
    print(f"Database stats: {stats}")
    
    # Get today's attendance
    today_records = db.get_daily_attendance()
    print(f"Today's attendance: {len(today_records)} records")
    
    # Add unknown face
    unknown_id = db.add_unknown_face(["test1.jpg", "test2.jpg"], dummy_embedding,
                                    "Test unknown face")
    
    print("✅ Database test completed!")