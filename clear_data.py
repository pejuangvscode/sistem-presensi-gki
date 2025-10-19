#!/usr/bin/env python3
"""
Clear Database Tool
Tool untuk menghapus data dan reset sistem ke kondisi awal
"""

import os
import sys
import shutil
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import get_config
from src.database import AttendanceDatabase


class DataCleaner:
    """Tool untuk membersihkan data sistem"""
    
    def __init__(self):
        self.config = get_config()
        self.db_path = Path(self.config.database_path)
        self.unknown_faces_dir = Path("data/unknown_faces")
        self.known_faces_dir = Path("data/known_faces")
        
    def clear_attendance_records(self):
        """Hapus semua record attendance saja"""
        print("🗑️  Clearing attendance records...")
        
        try:
            db = AttendanceDatabase(self.config.database_path)
            
            with db.get_connection() as conn:
                cursor = conn.cursor()
                
                # Hapus attendance records
                cursor.execute("DELETE FROM attendance")
                deleted_count = cursor.rowcount
                
                print(f"✅ Deleted {deleted_count} attendance records")
                
        except Exception as e:
            print(f"❌ Error clearing attendance: {e}")
    
    def clear_unknown_faces(self):
        """Hapus semua unknown faces"""
        print("🗑️  Clearing unknown faces...")
        
        try:
            # Clear unknown faces database records
            db = AttendanceDatabase(self.config.database_path)
            
            with db.get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute("DELETE FROM unknown_faces")
                deleted_count = cursor.rowcount
                
            # Clear unknown faces folder
            if self.unknown_faces_dir.exists():
                unknown_dirs = list(self.unknown_faces_dir.glob("unknown_*"))
                
                for unknown_dir in unknown_dirs:
                    shutil.rmtree(unknown_dir)
                    print(f"  Removed: {unknown_dir.name}")
                
                print(f"✅ Cleared {len(unknown_dirs)} unknown face collections")
                print(f"✅ Deleted {deleted_count} unknown face database records")
            else:
                print("✅ No unknown faces folder to clear")
                
        except Exception as e:
            print(f"❌ Error clearing unknown faces: {e}")
    
    def clear_all_people(self):
        """Hapus semua people dan embeddings"""
        print("🗑️  Clearing all people and face embeddings...")
        
        try:
            db = AttendanceDatabase(self.config.database_path)
            
            with db.get_connection() as conn:
                cursor = conn.cursor()
                
                # Hapus face embeddings dulu (foreign key constraint)
                cursor.execute("DELETE FROM face_embeddings")
                embeddings_count = cursor.rowcount
                
                # Hapus people
                cursor.execute("DELETE FROM people")
                people_count = cursor.rowcount
                
                print(f"✅ Deleted {people_count} people")
                print(f"✅ Deleted {embeddings_count} face embeddings")
            
            # Clear known faces folder
            if self.known_faces_dir.exists():
                face_dirs = [d for d in self.known_faces_dir.iterdir() 
                            if d.is_dir() and d.name != "__pycache__"]
                
                for face_dir in face_dirs:
                    if face_dir.name not in ["README.txt", "__pycache__"]:
                        shutil.rmtree(face_dir)
                        print(f"  Removed face folder: {face_dir.name}")
                
                print(f"✅ Cleared {len(face_dirs)} known face folders")
                
        except Exception as e:
            print(f"❌ Error clearing people: {e}")
    
    def clear_all_data(self):
        """Hapus SEMUA data (reset total)"""
        print("🗑️  CLEARING ALL DATA - TOTAL RESET!")
        print("⚠️  This will delete EVERYTHING in the database")
        
        try:
            # Clear database
            if self.db_path.exists():
                self.db_path.unlink()
                print("✅ Deleted database file")
            
            # Clear known faces
            if self.known_faces_dir.exists():
                face_dirs = [d for d in self.known_faces_dir.iterdir() 
                            if d.is_dir() and d.name not in ["__pycache__"]]
                
                for face_dir in face_dirs:
                    shutil.rmtree(face_dir)
                    print(f"  Removed: {face_dir.name}")
                
                print(f"✅ Cleared {len(face_dirs)} known face folders")
            
            # Clear unknown faces
            if self.unknown_faces_dir.exists():
                unknown_dirs = list(self.unknown_faces_dir.glob("unknown_*"))
                
                for unknown_dir in unknown_dirs:
                    shutil.rmtree(unknown_dir)
                
                print(f"✅ Cleared {len(unknown_dirs)} unknown face folders")
            
            # Reinitialize database
            print("🔄 Reinitializing database...")
            db = AttendanceDatabase(self.config.database_path)
            print("✅ Database reinitialized with clean schema")
            
        except Exception as e:
            print(f"❌ Error during total reset: {e}")
    
    def clear_logs(self):
        """Hapus log files"""
        print("🗑️  Clearing log files...")
        
        logs_dir = Path("logs")
        if logs_dir.exists():
            log_files = list(logs_dir.glob("*.log"))
            
            for log_file in log_files:
                log_file.unlink()
                print(f"  Removed: {log_file.name}")
            
            print(f"✅ Cleared {len(log_files)} log files")
        else:
            print("✅ No log files to clear")


def show_menu():
    """Show menu options"""
    print("\n" + "="*50)
    print("🧹 SISTEM PEMBERSIHAN DATA")
    print("="*50)
    print("1. Clear attendance records only (keep people)")
    print("2. Clear unknown faces only")
    print("3. Clear all people and embeddings")
    print("4. Clear log files")
    print("5. TOTAL RESET - Clear everything!")
    print("0. Exit")
    print("="*50)


def main():
    """Main function"""
    print("🧹 Data Cleaning Tool for GKI Attendance System")
    
    cleaner = DataCleaner()
    
    while True:
        show_menu()
        
        try:
            choice = input("\nSelect option (0-5): ").strip()
            
            if choice == "0":
                print("👋 Exiting...")
                break
            
            elif choice == "1":
                print("\n📋 This will delete all attendance records but keep registered people")
                confirm = input("Are you sure? (yes/no): ").lower()
                if confirm == "yes":
                    cleaner.clear_attendance_records()
                else:
                    print("❌ Cancelled")
            
            elif choice == "2":
                print("\n📋 This will delete all unknown faces (unregistered captures)")
                confirm = input("Are you sure? (yes/no): ").lower()
                if confirm == "yes":
                    cleaner.clear_unknown_faces()
                else:
                    print("❌ Cancelled")
            
            elif choice == "3":
                print("\n📋 This will delete all registered people and their face data")
                confirm = input("Are you sure? (yes/no): ").lower()
                if confirm == "yes":
                    cleaner.clear_all_people()
                else:
                    print("❌ Cancelled")
            
            elif choice == "4":
                print("\n📋 This will delete all log files")
                confirm = input("Are you sure? (yes/no): ").lower()
                if confirm == "yes":
                    cleaner.clear_logs()
                else:
                    print("❌ Cancelled")
            
            elif choice == "5":
                print("\n⚠️  TOTAL RESET - This will delete EVERYTHING!")
                print("   - All people and face data")
                print("   - All attendance records")
                print("   - All unknown faces")
                print("   - All logs")
                print("   - Database will be recreated")
                
                confirm = input("\nType 'RESET' to confirm total reset: ").strip()
                if confirm == "RESET":
                    cleaner.clear_all_data()
                    cleaner.clear_logs()
                    print("\n🎉 TOTAL RESET COMPLETED!")
                    print("   System is now clean and ready for fresh start")
                else:
                    print("❌ Total reset cancelled")
            
            else:
                print("❌ Invalid option")
            
        except KeyboardInterrupt:
            print("\n👋 Exiting...")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()