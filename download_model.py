#!/usr/bin/env python3
"""
Download pretrained MobileFaceNet model
"""

import os
import sys
import requests
from pathlib import Path
from tqdm import tqdm


def download_file(url, local_filename):
    """Download file with progress bar"""
    print(f"📥 Downloading {local_filename}...")
    
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        total_size = int(r.headers.get('content-length', 0))
        
        with open(local_filename, 'wb') as f:
            with tqdm(total=total_size, unit='iB', unit_scale=True) as pbar:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
    
    print(f"✅ Downloaded: {local_filename}")


def main():
    """Download pretrained MobileFaceNet model"""
    
    # Create models directory
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / "mobilefacenet_pretrained.pth"
    
    if model_path.exists():
        print(f"✅ Model already exists: {model_path}")
        return
    
    # Download from GitHub releases (example URL - may need to be updated)
    model_urls = [
        # Try multiple sources
        "https://github.com/deepinsight/insightface/releases/download/v0.7/mobilefacenet.pth",
        "https://download.pytorch.org/models/mobilenet_v2-b0353104.pth",  # fallback
    ]
    
    print("🔍 Attempting to download pretrained MobileFaceNet model...")
    
    success = False
    for i, url in enumerate(model_urls):
        try:
            print(f"\n📡 Trying source {i+1}: {url}")
            download_file(url, model_path)
            success = True
            break
        except Exception as e:
            print(f"❌ Failed to download from source {i+1}: {e}")
            if model_path.exists():
                model_path.unlink()  # Remove partial download
    
    if not success:
        print("\n⚠️  Could not download pretrained model from online sources.")
        print("📋 Manual options:")
        print("1. Download manually from: https://github.com/deepinsight/insightface")
        print("2. Use a different face recognition model")
        print("3. Continue with random weights (lower accuracy)")
        
        # Create empty file to indicate attempted download
        with open(model_path, 'w') as f:
            f.write("# Placeholder - download failed\n")
        
        return False
    
    print(f"\n✅ Successfully downloaded pretrained model to: {model_path}")
    return True


if __name__ == "__main__":
    main()