#!/usr/bin/env python3
"""
Database Reset and Multiple People Setup Tool
Tool untuk reset database dan setup multiple people untuk testing
"""

import sys
import sqlite3
import os
from pathlib import Path

# Add src to path
sys.path.append('src')

from database import AttendanceDatabase
from config import get_config

def reset_database():
    """Reset database completely"""
    print("🧹 Resetting database...")
    
    db_path = "data/attendance.db"
    
    if os.path.exists(db_path):
        os.remove(db_path)
        print("✅ Old database removed")
    
    # Create fresh database
    db = AttendanceDatabase(db_path)
    print("✅ Fresh database created")
    
    return db

def add_test_people(db):
    """Add multiple test people to database"""
    print("👥 Adding test people...")
    
    test_people = [
        {"name": "Test Person 1", "role": "member"},
        {"name": "Test Person 2", "role": "member"},
        {"name": "Test Person 3", "role": "visitor"},
    ]
    
    added_people = []
    for person_data in test_people:
        person_id = db.add_person(
            name=person_data["name"],
            role=person_data["role"],
            notes="Test person for validation"
        )
        added_people.append({"id": person_id, **person_data})
        print(f"   ✅ Added: {person_data['name']} (ID: {person_id})")
    
    return added_people

def show_current_status():
    """Show current database status"""
    print("\n📊 Current Database Status:")
    
    try:
        db = AttendanceDatabase("data/attendance.db")
        embeddings_matrix, person_ids = db.get_all_embeddings_matrix()
        
        # Get people info
        conn = sqlite3.connect("data/attendance.db")
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM people")
        people = cursor.fetchall()
        
        print(f"   Total people: {len(people)}")
        print(f"   Total embeddings: {len(embeddings_matrix)}")
        print(f"   Unique people with embeddings: {len(set(person_ids)) if person_ids else 0}")
        
        print("\n👥 People Details:")
        for person in people:
            person_id = person[0]
            person_name = person[1]
            
            cursor.execute("SELECT COUNT(*) FROM face_embeddings WHERE person_id = ?", (person_id,))
            embedding_count = cursor.fetchone()[0]
            
            print(f"   ID {person_id}: {person_name} ({embedding_count} embeddings)")
        
        conn.close()
        
    except Exception as e:
        print(f"   ❌ Error reading database: {e}")

def main():
    """Main function"""
    print("🔧 DATABASE MANAGEMENT TOOL")
    print("="*50)
    
    show_current_status()
    
    print("\nOptions:")
    print("1. Reset database completely")
    print("2. Add test people (keep existing data)")
    print("3. Show status only")
    print("0. Exit")
    
    choice = input("\nSelect option (0-3): ").strip()
    
    if choice == "1":
        confirm = input("⚠️  This will DELETE all data! Continue? (yes/no): ")
        if confirm.lower() == "yes":
            db = reset_database()
            add_test_people(db)
            print("\n✅ Database reset complete with test people")
        else:
            print("❌ Operation cancelled")
    
    elif choice == "2":
        try:
            db = AttendanceDatabase("data/attendance.db")
            add_test_people(db)
            print("\n✅ Test people added")
        except Exception as e:
            print(f"❌ Error: {e}")
    
    elif choice == "3":
        print("📊 Status shown above")
    
    elif choice == "0":
        print("👋 Exiting...")
    
    else:
        print("❌ Invalid option")
    
    print("\n" + "="*50)
    print("💡 Tips:")
    print("   - Use main.py with 'T' key to toggle strict mode")
    print("   - Use 'A' key to add real people from camera")
    print("   - Multiple people in database will help reduce false positives")

if __name__ == "__main__":
    main()