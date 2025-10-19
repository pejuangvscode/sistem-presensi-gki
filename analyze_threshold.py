#!/usr/bin/env python3
"""
Advanced Threshold Analyzer
Analisis mendalam untuk threshold optimal berdasarkan data aktual
"""

import sys
import numpy as np

# Add src to path
sys.path.append('src')

from database import AttendanceDatabase
import sqlite3

def analyze_current_database():
    """Analisis database saat ini untuk rekomendasi threshold"""
    
    print("🔬 ADVANCED THRESHOLD ANALYZER")
    print("="*60)
    
    # Load database
    db = AttendanceDatabase("data/attendance.db")
    embeddings_matrix, person_ids = db.get_all_embeddings_matrix()
    
    if len(embeddings_matrix) < 2:
        print("❌ Need at least 2 embeddings for analysis")
        return
    
    # Get people info
    conn = sqlite3.connect("data/attendance.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM people")
    people = cursor.fetchall()
    
    unique_people = len(set(person_ids))
    
    print(f"📊 Database Overview:")
    print(f"   Total embeddings: {len(embeddings_matrix)}")
    print(f"   Total people: {len(people)}")
    print(f"   Unique people with embeddings: {unique_people}")
    
    # Calculate all similarities
    same_person_sims = []
    different_person_sims = []
    
    for i in range(len(embeddings_matrix)):
        for j in range(i + 1, len(embeddings_matrix)):
            sim = np.dot(embeddings_matrix[i], embeddings_matrix[j])
            
            if person_ids[i] == person_ids[j]:
                same_person_sims.append(sim)
            else:
                different_person_sims.append(sim)
    
    print(f"\n🎯 Similarity Analysis:")
    
    if same_person_sims:
        print(f"\n✅ Same Person Similarities ({len(same_person_sims)} pairs):")
        print(f"   Min: {min(same_person_sims):.4f}")
        print(f"   Max: {max(same_person_sims):.4f}")
        print(f"   Mean: {np.mean(same_person_sims):.4f} ± {np.std(same_person_sims):.4f}")
        print(f"   25th percentile: {np.percentile(same_person_sims, 25):.4f}")
        print(f"   75th percentile: {np.percentile(same_person_sims, 75):.4f}")
    
    if different_person_sims:
        print(f"\n❌ Different Person Similarities ({len(different_person_sims)} pairs):")
        print(f"   Min: {min(different_person_sims):.4f}")
        print(f"   Max: {max(different_person_sims):.4f}")
        print(f"   Mean: {np.mean(different_person_sims):.4f} ± {np.std(different_person_sims):.4f}")
        print(f"   25th percentile: {np.percentile(different_person_sims, 25):.4f}")
        print(f"   75th percentile: {np.percentile(different_person_sims, 75):.4f}")
        
        # Critical analysis
        max_different = max(different_person_sims)
        min_same = min(same_person_sims) if same_person_sims else 1.0
        
        print(f"\n🚨 CRITICAL ANALYSIS:")
        print(f"   Highest different-person similarity: {max_different:.4f}")
        print(f"   Lowest same-person similarity: {min_same:.4f}")
        print(f"   Safety gap: {min_same - max_different:.4f}")
        
        if min_same - max_different < 0.05:
            print(f"   ⚠️  DANGER: Very small gap! High risk of false positives!")
        elif min_same - max_different < 0.1:
            print(f"   ⚠️  WARNING: Small gap, need high threshold")
        else:
            print(f"   ✅ Good separation between groups")
    
    # Threshold recommendations
    print(f"\n🎯 THRESHOLD RECOMMENDATIONS:")
    
    if different_person_sims and same_person_sims:
        max_diff = max(different_person_sims)
        min_same = min(same_person_sims)
        
        # Conservative thresholds
        safe_threshold = max_diff + 0.01
        very_safe_threshold = max_diff + 0.02
        ultra_safe_threshold = max_diff + 0.05
        
        print(f"   📍 Current highest false positive risk: {max_diff:.4f}")
        print(f"   🟡 Minimum safe threshold: {safe_threshold:.4f}")
        print(f"   🟠 Very safe threshold: {very_safe_threshold:.4f}")
        print(f"   🔴 Ultra safe threshold: {ultra_safe_threshold:.4f}")
        
        # Mode recommendations
        if unique_people <= 2:
            recommended = max(ultra_safe_threshold, 0.92)
            print(f"\n🛡️  RECOMMENDED FOR YOUR DATABASE: {recommended:.4f}")
            print(f"   Reason: Few people in database - use ultra strict mode")
        else:
            recommended = very_safe_threshold
            print(f"\n✅ RECOMMENDED FOR YOUR DATABASE: {recommended:.4f}")
    
    else:
        print(f"\n🛡️  RECOMMENDED: 0.92+ (single person database)")
    
    # Test current thresholds
    print(f"\n🧪 THRESHOLD PERFORMANCE TEST:")
    test_thresholds = [0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95]
    
    for threshold in test_thresholds:
        if same_person_sims:
            correct_same = sum(1 for s in same_person_sims if s >= threshold)
            same_accuracy = correct_same / len(same_person_sims) * 100
        else:
            same_accuracy = 0
        
        if different_person_sims:
            false_positives = sum(1 for s in different_person_sims if s >= threshold)
            false_positive_rate = false_positives / len(different_person_sims) * 100
        else:
            false_positive_rate = 0
        
        # Overall score (minimize false positives while keeping same person accuracy high)
        if same_accuracy > 0:
            score = same_accuracy - (false_positive_rate * 2)  # Penalize false positives heavily
        else:
            score = -false_positive_rate
        
        status = "🔴 HIGH RISK" if false_positive_rate > 0 else "✅ SAFE"
        
        print(f"   Threshold {threshold:.3f}: Same={same_accuracy:.1f}%, FalsePos={false_positive_rate:.1f}%, Score={score:.1f} {status}")
    
    conn.close()

if __name__ == "__main__":
    analyze_current_database()