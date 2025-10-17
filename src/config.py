"""
Configuration Manager
Handles loading and validation of configuration settings from YAML files.
"""

import yaml
import os
from typing import Dict, Any, Optional, List
from pathlib import Path
import logging


class Config:
    """Configuration manager for attendance system"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = config_path
        self._config = {}
        self.load_config()
    
    def load_config(self) -> None:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self._config = yaml.safe_load(f)
            
            # Validate required sections
            self._validate_config()
            print(f"✓ Configuration loaded from: {self.config_path}")
            
        except FileNotFoundError:
            print(f"⚠️  Config file not found: {self.config_path}")
            print("Using default configuration...")
            self._load_default_config()
            
        except yaml.YAMLError as e:
            print(f"❌ Error parsing YAML config: {e}")
            print("Using default configuration...")
            self._load_default_config()
    
    def _validate_config(self) -> None:
        """Validate required configuration sections"""
        required_sections = ['model', 'camera', 'recognition', 'database']
        
        for section in required_sections:
            if section not in self._config:
                raise ValueError(f"Missing required config section: {section}")
    
    def _load_default_config(self) -> None:
        """Load default configuration if file is missing"""
        self._config = {
            'model': {
                'mobilefacenet': {
                    'embedding_size': 128,
                    'threshold': 0.6,
                    'local_path': 'models/mobilefacenet_pretrained.pth'
                },
                'face_detection': {
                    'type': 'haar',
                    'min_face_size': 40,
                    'confidence_threshold': 0.9
                }
            },
            'camera': {
                'source': 0,
                'width': 640,
                'height': 480,
                'fps': 30
            },
            'recognition': {
                'similarity_threshold': 0.6,
                'max_faces_per_frame': 5
            },
            'unknown_face_collection': {
                'enabled': True,
                'frames_to_collect': 15,
                'max_tracking_distance': 100,
                'tracking_timeout': 10
            },
            'attendance': {
                'cooldown_minutes': 60,
                'working_hours': {'start': '07:00', 'end': '21:00'}
            },
            'database': {
                'type': 'sqlite',
                'path': 'data/attendance.db'
            },
            'logging': {
                'level': 'INFO',
                'file_path': 'logs/attendance.log'
            },
            'ui': {
                'window_title': 'Sistem Presensi GKI Karawaci',
                'show_confidence': True,
                'box_colors': {
                    'known_present': [0, 255, 0],
                    'known_cooldown': [0, 165, 255],
                    'unknown': [0, 0, 255]
                }
            },
            'church': {
                'name': 'GKI Karawaci',
                'address': 'Karawaci, Tangerang'
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation
        
        Args:
            key: Configuration key (e.g., 'model.embedding_size')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value using dot notation
        
        Args:
            key: Configuration key
            value: Value to set
        """
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save_config(self, path: Optional[str] = None) -> None:
        """
        Save current configuration to file
        
        Args:
            path: Optional path to save to (default: original config path)
        """
        save_path = path or self.config_path
        
        # Create directory if it doesn't exist
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                yaml.dump(self._config, f, default_flow_style=False, 
                         allow_unicode=True, indent=2)
            print(f"✓ Configuration saved to: {save_path}")
            
        except Exception as e:
            print(f"❌ Error saving config: {e}")
    
    # Convenience properties for commonly used settings
    @property
    def model_path(self) -> str:
        """Get model file path"""
        return self.get('model.mobilefacenet.local_path', 'models/mobilefacenet.pth')
    
    @property
    def embedding_size(self) -> int:
        """Get embedding size"""
        return self.get('model.mobilefacenet.embedding_size', 128)
    
    @property
    def recognition_threshold(self) -> float:
        """Get recognition threshold"""
        return self.get('recognition.similarity_threshold', 0.6)
    
    @property
    def camera_source(self) -> int:
        """Get camera source"""
        return self.get('camera.source', 0)
    
    @property
    def camera_resolution(self) -> tuple:
        """Get camera resolution as (width, height)"""
        return (
            self.get('camera.width', 640),
            self.get('camera.height', 480)
        )
    
    @property
    def database_path(self) -> str:
        """Get database path"""
        return self.get('database.path', 'data/attendance.db')
    
    @property
    def unknown_frames_count(self) -> int:
        """Get number of frames to collect for unknown faces"""
        return self.get('unknown_face_collection.frames_to_collect', 15)
    
    @property
    def attendance_cooldown(self) -> int:
        """Get attendance cooldown in minutes"""
        return self.get('attendance.cooldown_minutes', 60)
    
    @property
    def log_level(self) -> str:
        """Get logging level"""
        return self.get('logging.level', 'INFO')
    
    @property
    def log_file(self) -> str:
        """Get log file path"""
        return self.get('logging.file_path', 'logs/attendance.log')
    
    @property
    def is_raspberry_pi_mode(self) -> bool:
        """Check if Raspberry Pi optimizations are enabled"""
        return self.get('performance.raspberry_pi_mode', False)
    
    @property
    def box_colors(self) -> Dict[str, List[int]]:
        """Get box colors for different face states"""
        return self.get('ui.box_colors', {
            'known_present': [0, 255, 0],
            'known_cooldown': [0, 165, 255], 
            'unknown': [0, 0, 255]
        })
    
    @property
    def church_name(self) -> str:
        """Get church name"""
        return self.get('church.name', 'GKI Karawaci')
    
    def print_config(self) -> None:
        """Print current configuration in a readable format"""
        print("\n" + "="*50)
        print("CURRENT CONFIGURATION")
        print("="*50)
        
        def print_dict(d: Dict[str, Any], indent: int = 0) -> None:
            for key, value in d.items():
                if isinstance(value, dict):
                    print("  " * indent + f"{key}:")
                    print_dict(value, indent + 1)
                else:
                    print("  " * indent + f"{key}: {value}")
        
        print_dict(self._config)
        print("="*50 + "\n")


# Global configuration instance
_config = None

def get_config(config_path: str = "config/config.yaml") -> Config:
    """
    Get global configuration instance
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration instance
    """
    global _config
    if _config is None:
        _config = Config(config_path)
    return _config


def reload_config(config_path: str = "config/config.yaml") -> Config:
    """
    Reload configuration from file
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        New configuration instance
    """
    global _config
    _config = Config(config_path)
    return _config


if __name__ == "__main__":
    # Test configuration
    config = get_config()
    config.print_config()
    
    # Test getting values
    print("Model path:", config.model_path)
    print("Embedding size:", config.embedding_size)
    print("Recognition threshold:", config.recognition_threshold)
    print("Camera resolution:", config.camera_resolution)
    print("Church name:", config.church_name)