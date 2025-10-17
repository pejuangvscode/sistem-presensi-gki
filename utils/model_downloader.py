"""
Model Downloader Utility
Downloads and manages pretrained models for face recognition.
"""

import os
import requests
import hashlib
from pathlib import Path
from typing import Optional, Dict, Callable
from tqdm import tqdm
import torch


class ModelDownloader:
    """Utility class for downloading pretrained models"""
    
    # Available pretrained models
    AVAILABLE_MODELS = {
        'mobilefacenet_ms1mv2': {
            'url': 'https://github.com/deepinsight/insightface/releases/download/v0.0/mobilefacenet-res2net.pth',
            'filename': 'mobilefacenet_ms1mv2.pth',
            'sha256': None,  # Add checksum if available
            'description': 'MobileFaceNet trained on MS1M-RetinaFace dataset'
        },
        'mobilefacenet_webface': {
            'url': 'https://drive.google.com/uc?id=1hRI8YhlfQvLS0FXtIHo-G3nrmhf_kCPK',
            'filename': 'mobilefacenet_webface.pth', 
            'sha256': None,
            'description': 'MobileFaceNet trained on WebFace dataset'
        }
    }
    
    def __init__(self, models_dir: str = 'models'):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
    
    def download_file(self, url: str, filepath: str, 
                     progress_callback: Optional[Callable] = None) -> bool:
        """
        Download a file with progress bar
        
        Args:
            url: URL to download from
            filepath: Local path to save file
            progress_callback: Optional callback for progress updates
            
        Returns:
            True if download successful, False otherwise
        """
        try:
            print(f"Downloading from: {url}")
            print(f"Saving to: {filepath}")
            
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(filepath, 'wb') as f:
                if total_size > 0:
                    progress_bar = tqdm(total=total_size, unit='B', unit_scale=True)
                    
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            progress_bar.update(len(chunk))
                            
                            if progress_callback:
                                progress_callback(len(chunk))
                    
                    progress_bar.close()
                else:
                    # No content-length header, download without progress
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
            
            print(f"✓ Download completed: {filepath}")
            return True
            
        except Exception as e:
            print(f"❌ Download failed: {e}")
            # Clean up partial file
            if os.path.exists(filepath):
                os.remove(filepath)
            return False
    
    def verify_checksum(self, filepath: str, expected_sha256: str) -> bool:
        """
        Verify file checksum
        
        Args:
            filepath: Path to file to verify
            expected_sha256: Expected SHA256 hash
            
        Returns:
            True if checksum matches, False otherwise
        """
        if not expected_sha256:
            return True  # Skip verification if no checksum provided
        
        try:
            sha256_hash = hashlib.sha256()
            with open(filepath, 'rb') as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(chunk)
            
            actual_sha256 = sha256_hash.hexdigest()
            
            if actual_sha256 == expected_sha256:
                print("✓ Checksum verification passed")
                return True
            else:
                print(f"❌ Checksum mismatch!")
                print(f"Expected: {expected_sha256}")
                print(f"Actual: {actual_sha256}")
                return False
                
        except Exception as e:
            print(f"❌ Checksum verification failed: {e}")
            return False
    
    def download_model(self, model_name: str, force_download: bool = False) -> Optional[str]:
        """
        Download a pretrained model
        
        Args:
            model_name: Name of model to download
            force_download: Force re-download even if file exists
            
        Returns:
            Path to downloaded model file, or None if failed
        """
        if model_name not in self.AVAILABLE_MODELS:
            print(f"❌ Unknown model: {model_name}")
            print(f"Available models: {list(self.AVAILABLE_MODELS.keys())}")
            return None
        
        model_info = self.AVAILABLE_MODELS[model_name]
        filepath = self.models_dir / model_info['filename']
        
        # Check if file already exists
        if filepath.exists() and not force_download:
            print(f"✓ Model already exists: {filepath}")
            
            # Verify checksum if available
            if model_info['sha256']:
                if self.verify_checksum(str(filepath), model_info['sha256']):
                    return str(filepath)
                else:
                    print("⚠️  Checksum verification failed, re-downloading...")
            else:
                return str(filepath)
        
        # Download the model
        print(f"📥 Downloading {model_name}...")
        print(f"Description: {model_info['description']}")
        
        success = self.download_file(model_info['url'], str(filepath))
        
        if success:
            # Verify checksum if available
            if model_info['sha256']:
                if not self.verify_checksum(str(filepath), model_info['sha256']):
                    os.remove(str(filepath))
                    return None
            
            return str(filepath)
        else:
            return None
    
    def list_available_models(self) -> None:
        """Print list of available models"""
        print("\n" + "="*60)
        print("AVAILABLE PRETRAINED MODELS")
        print("="*60)
        
        for name, info in self.AVAILABLE_MODELS.items():
            print(f"\n📦 {name}")
            print(f"   Description: {info['description']}")
            print(f"   Filename: {info['filename']}")
            
            # Check if already downloaded
            filepath = self.models_dir / info['filename']
            if filepath.exists():
                size_mb = filepath.stat().st_size / (1024 * 1024)
                print(f"   Status: ✓ Downloaded ({size_mb:.1f} MB)")
            else:
                print(f"   Status: ⬇️  Not downloaded")
        
        print("="*60)
    
    def list_downloaded_models(self) -> list:
        """
        Get list of downloaded model files
        
        Returns:
            List of downloaded model file paths
        """
        downloaded = []
        
        for filepath in self.models_dir.glob('*.pth'):
            if filepath.is_file():
                downloaded.append(str(filepath))
        
        return downloaded
    
    def delete_model(self, model_name: str) -> bool:
        """
        Delete a downloaded model
        
        Args:
            model_name: Name of model to delete
            
        Returns:
            True if deleted successfully, False otherwise
        """
        if model_name not in self.AVAILABLE_MODELS:
            print(f"❌ Unknown model: {model_name}")
            return False
        
        filepath = self.models_dir / self.AVAILABLE_MODELS[model_name]['filename']
        
        if filepath.exists():
            try:
                os.remove(str(filepath))
                print(f"✓ Deleted model: {filepath}")
                return True
            except Exception as e:
                print(f"❌ Failed to delete model: {e}")
                return False
        else:
            print(f"⚠️  Model not found: {filepath}")
            return False
    
    def validate_model(self, model_path: str) -> bool:
        """
        Validate that a model file can be loaded
        
        Args:
            model_path: Path to model file
            
        Returns:
            True if model is valid, False otherwise
        """
        try:
            # Try loading the model
            checkpoint = torch.load(model_path, map_location='cpu')
            print(f"✓ Model validation passed: {model_path}")
            
            # Print some info about the model
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    num_params = len(checkpoint['state_dict'])
                    print(f"   Parameters in state_dict: {num_params}")
                elif 'model' in checkpoint:
                    num_params = len(checkpoint['model'])
                    print(f"   Parameters in model: {num_params}")
            
            return True
            
        except Exception as e:
            print(f"❌ Model validation failed: {e}")
            return False


def download_default_model(models_dir: str = 'models') -> Optional[str]:
    """
    Download the default recommended model
    
    Args:
        models_dir: Directory to save models
        
    Returns:
        Path to downloaded model or None if failed
    """
    downloader = ModelDownloader(models_dir)
    
    print("📥 Downloading default MobileFaceNet model...")
    print("This may take a few minutes depending on your internet connection.")
    
    # Try to download the best available model
    for model_name in ['mobilefacenet_ms1mv2', 'mobilefacenet_webface']:
        model_path = downloader.download_model(model_name)
        if model_path:
            if downloader.validate_model(model_path):
                print(f"✅ Successfully downloaded and validated: {model_path}")
                return model_path
            else:
                print(f"⚠️  Model downloaded but validation failed: {model_path}")
    
    print("❌ Failed to download any pretrained model")
    print("You can train your own model using the training script")
    return None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Model downloader for face recognition')
    parser.add_argument('--list', action='store_true',
                       help='List available models')
    parser.add_argument('--download', type=str,
                       help='Download specific model by name')
    parser.add_argument('--download-default', action='store_true',
                       help='Download default recommended model')
    parser.add_argument('--models-dir', type=str, default='models',
                       help='Directory to save models')
    parser.add_argument('--force', action='store_true',
                       help='Force re-download even if file exists')
    parser.add_argument('--validate', type=str,
                       help='Validate a model file')
    
    args = parser.parse_args()
    
    downloader = ModelDownloader(args.models_dir)
    
    if args.list:
        downloader.list_available_models()
    
    elif args.download:
        model_path = downloader.download_model(args.download, args.force)
        if model_path:
            downloader.validate_model(model_path)
    
    elif args.download_default:
        download_default_model(args.models_dir)
    
    elif args.validate:
        downloader.validate_model(args.validate)
    
    else:
        print("Please specify an action. Use --help for options.")
        downloader.list_available_models()