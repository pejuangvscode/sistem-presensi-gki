#!/usr/bin/env python3
"""
Threshold Testing Tool
Tool untuk menguji dan mengoptimalkan threshold face recognition
"""

import sys
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append('src')

from database import AttendanceDatabase
from models import create_mobilefacenet
from config import get_config
import torch
from torchvision import transforms
import cv2

def test_threshold_analysis():
    """Test current threshold with database analysis"""
    
    print("🔧 THRESHOLD ANALYSIS TOOL")
    print("="*50)
    
    # Load configuration
    config = get_config()
    current_threshold = config.recognition_threshold
    
    print(f"Current threshold: {current_threshold}")
    
    # Load database
    db = AttendanceDatabase(config.database_path)
    embeddings_matrix, person_ids = db.get_all_embeddings_matrix()
    
    print(f"Database contains {len(embeddings_matrix)} embeddings from {len(set(person_ids))} people")
    
    if len(embeddings_matrix) < 2:
        print("⚠️  Need at least 2 embeddings for analysis")
        return
    
    # Calculate all pairwise similarities
    similarities = []
    same_person_pairs = []
    different_person_pairs = []
    
    for i in range(len(embeddings_matrix)):
        for j in range(i+1, len(embeddings_matrix)):
            sim = np.dot(embeddings_matrix[i], embeddings_matrix[j])
            similarities.append(sim)
            
            if person_ids[i] == person_ids[j]:
                same_person_pairs.append(sim)
            else:
                different_person_pairs.append(sim)
    
    print(f"\n📊 Similarity Statistics:")
    print(f"   All pairs: {len(similarities)}")
    print(f"   Same person pairs: {len(same_person_pairs)}")
    print(f"   Different person pairs: {len(different_person_pairs)}")
    
    if same_person_pairs:
        print(f"\n✅ Same Person Similarities:")
        print(f"   Min: {min(same_person_pairs):.4f}")
        print(f"   Max: {max(same_person_pairs):.4f}")
        print(f"   Mean: {np.mean(same_person_pairs):.4f}")
        print(f"   Std: {np.std(same_person_pairs):.4f}")
    
    if different_person_pairs:
        print(f"\n❌ Different Person Similarities:")
        print(f"   Min: {min(different_person_pairs):.4f}")
        print(f"   Max: {max(different_person_pairs):.4f}")
        print(f"   Mean: {np.mean(different_person_pairs):.4f}")
        print(f"   Std: {np.std(different_person_pairs):.4f}")
        
        # Calculate optimal threshold
        max_different = max(different_person_pairs)
        min_same = min(same_person_pairs) if same_person_pairs else 1.0
        
        # Optimal threshold should be between highest different-person similarity 
        # and lowest same-person similarity
        optimal_threshold = (max_different + min_same) / 2
        safe_threshold = max_different + 0.05  # Add safety margin
        
        print(f"\n🎯 Threshold Recommendations:")
        print(f"   Gap between groups: {min_same - max_different:.4f}")
        print(f"   Optimal threshold: {optimal_threshold:.4f}")
        print(f"   Safe threshold: {safe_threshold:.4f}")
        print(f"   Current threshold: {current_threshold:.4f}")
        
        if current_threshold <= max_different:
            print(f"   ❌ CURRENT THRESHOLD TOO LOW!")
            print(f"   ⚠️  Will cause false positives (different people as same)")
            print(f"   ✅ Recommended: Use {safe_threshold:.3f} or higher")
        elif current_threshold >= min_same:
            print(f"   ⚠️  Current threshold might be too high")
            print(f"   📝 May cause false negatives (same person as different)")
        else:
            print(f"   ✅ Current threshold is in acceptable range")
    
    # Test different threshold values
    print(f"\n🧪 Threshold Performance Test:")
    test_thresholds = [0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8]
    
    for threshold in test_thresholds:
        correct_same = sum(1 for sim in same_person_pairs if sim >= threshold) if same_person_pairs else 0
        incorrect_different = sum(1 for sim in different_person_pairs if sim >= threshold) if different_person_pairs else 0
        
        total_same = len(same_person_pairs)
        total_different = len(different_person_pairs)
        
        if total_same > 0:
            same_accuracy = correct_same / total_same * 100
        else:
            same_accuracy = 0
            
        if total_different > 0:
            different_accuracy = (total_different - incorrect_different) / total_different * 100
        else:
            different_accuracy = 100
        
        print(f"   Threshold {threshold:.3f}: Same={same_accuracy:.1f}%, Different={different_accuracy:.1f}%")

def test_face_similarity(image1_path, image2_path):
    """Test similarity between two specific face images"""
    
    print(f"\n🔍 Testing similarity between two images")
    print(f"Image 1: {image1_path}")
    print(f"Image 2: {image2_path}")
    
    # Load model
    config = get_config()
    model = create_mobilefacenet(
        embedding_size=config.embedding_size,
        pretrained=config.model_path,
        use_persistent_weights=True
    )
    model.eval()
    
    # Image preprocessing
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Load and process images
    def process_image(img_path):
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Could not load image: {img_path}")
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Transform and get embedding
        img_tensor = transform(img_rgb).unsqueeze(0)
        with torch.no_grad():
            embedding = model.get_embedding(img_tensor, normalize=True)
        
        return embedding.numpy().flatten()
    
    try:
        embed1 = process_image(image1_path)
        embed2 = process_image(image2_path)
        
        # Calculate similarity
        similarity = np.dot(embed1, embed2)
        
        print(f"Similarity: {similarity:.4f}")
        print(f"Current threshold: {config.recognition_threshold:.4f}")
        
        if similarity >= config.recognition_threshold:
            print("✅ Would be recognized as SAME person")
        else:
            print("❌ Would be recognized as DIFFERENT person")
            
    except Exception as e:
        print(f"❌ Error processing images: {e}")

def main():
    """Main function"""
    
    if len(sys.argv) > 2:
        # Test specific images
        test_face_similarity(sys.argv[1], sys.argv[2])
    else:
        # General threshold analysis
        test_threshold_analysis()
    
    print(f"\n" + "="*50)
    print("Usage:")
    print("  python test_threshold.py                    # Analyze database")
    print("  python test_threshold.py img1.jpg img2.jpg  # Compare two images")

if __name__ == "__main__":
    main()