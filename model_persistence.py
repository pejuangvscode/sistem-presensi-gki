"""
Model Persistence System for Face Recognition
Membuat dan menyimpan model weights yang konsisten
"""
import os
import torch
import torch.nn as nn
from datetime import datetime
import sys

# Add src to path
sys.path.append('src')
from models import create_mobilefacenet

class ModelPersistence:
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.model_filename = "mobilefacenet_weights.pth"
        self.model_info_filename = "model_info.txt"
        
        # Create models directory if it doesn't exist
        os.makedirs(models_dir, exist_ok=True)
        
    def save_model(self, model):
        """Save model weights to file"""
        model_path = os.path.join(self.models_dir, self.model_filename)
        
        # Save model state dict
        torch.save(model.state_dict(), model_path)
        
        # Save model info
        info_path = os.path.join(self.models_dir, self.model_info_filename)
        with open(info_path, 'w') as f:
            f.write(f"Model created: {datetime.now()}\n")
            f.write(f"Model type: MobileFaceNet\n")
            f.write(f"Embedding size: 128\n")
            f.write(f"Model file: {self.model_filename}\n")
        
        print(f"Model saved to: {model_path}")
        return model_path
    
    def load_model(self):
        """Load model weights from file"""
        model_path = os.path.join(self.models_dir, self.model_filename)
        
        if not os.path.exists(model_path):
            print(f"No saved model found at {model_path}")
            return None
        
        # Create model
        model = create_mobilefacenet()
        
        # Load weights
        try:
            state_dict = torch.load(model_path, map_location='cpu')
            model.load_state_dict(state_dict)
            model.eval()
            
            print(f"Model loaded from: {model_path}")
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            return None
    
    def model_exists(self):
        """Check if saved model exists"""
        model_path = os.path.join(self.models_dir, self.model_filename)
        return os.path.exists(model_path)
    
    def get_model_info(self):
        """Get information about saved model"""
        info_path = os.path.join(self.models_dir, self.model_info_filename)
        if os.path.exists(info_path):
            with open(info_path, 'r') as f:
                return f.read()
        return "No model info available"
    
    def create_initial_model(self):
        """Create and save initial model with fixed weights"""
        print("Creating initial model with fixed weights...")
        
        # Create model
        model = create_mobilefacenet()
        
        # Set deterministic weights by using a fixed seed
        torch.manual_seed(42)
        
        # Initialize with Xavier uniform
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        # Save model
        self.save_model(model)
        print("Initial model created and saved successfully!")
        
        return model

def main():
    """Main function to create initial model"""
    print("=== Model Persistence System ===")
    
    persistence = ModelPersistence()
    
    if persistence.model_exists():
        print("Model already exists!")
        print(persistence.get_model_info())
        
        # Load and test model
        model = persistence.load_model()
        if model is not None:
            print("Model loaded successfully!")
            print(f"Model type: {type(model).__name__}")
        
        # Ask if user wants to recreate
        choice = input("Do you want to recreate the model? (y/n): ")
        if choice.lower() == 'y':
            model = persistence.create_initial_model()
    else:
        print("No existing model found. Creating new model...")
        model = persistence.create_initial_model()
    
    print("\nModel persistence setup complete!")
    print(f"Model saved in: {persistence.models_dir}")

if __name__ == "__main__":
    main()