#!/usr/bin/env python3
"""
Setup Script for GKI Attendance System
Handles installation, configuration, and initial setup.
"""

import os
import sys
import subprocess
from pathlib import Path
import shutil
from typing import List, Dict, Any


class AttendanceSystemSetup:
    """Setup utility for GKI Attendance System"""
    
    def __init__(self):
        self.project_root = Path.cwd()
        self.venv_path = self.project_root / "venv"
        self.python_executable = sys.executable
        
    def print_banner(self):
        """Print setup banner"""
        print("="*60)
        print("       SETUP SISTEM PRESENSI GKI KARAWACI")
        print("="*60)
        print()
        
    def check_python_version(self) -> bool:
        """Check Python version compatibility"""
        print("🐍 Checking Python version...")
        
        version = sys.version_info
        if version.major < 3 or (version.major == 3 and version.minor < 8):
            print(f"❌ Python 3.8+ required, found {version.major}.{version.minor}")
            return False
        
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} - OK")
        return True
    
    def check_system_dependencies(self) -> Dict[str, bool]:
        """Check system dependencies"""
        print("\n🔍 Checking system dependencies...")
        
        dependencies = {
            'git': False,
            'cmake': False,
            'opencv': False
        }
        
        # Check git
        try:
            result = subprocess.run(['git', '--version'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                dependencies['git'] = True
                print("✅ git - OK")
            else:
                print("❌ git - Not found")
        except (FileNotFoundError, subprocess.TimeoutExpired):
            print("❌ git - Not found")
        
        # Check cmake (optional but recommended)
        try:
            result = subprocess.run(['cmake', '--version'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                dependencies['cmake'] = True
                print("✅ cmake - OK")
            else:
                print("⚠️  cmake - Not found (optional for some packages)")
        except (FileNotFoundError, subprocess.TimeoutExpired):
            print("⚠️  cmake - Not found (optional for some packages)")
        
        # Check OpenCV system installation
        try:
            import cv2
            dependencies['opencv'] = True
            print(f"✅ OpenCV - OK (version {cv2.__version__})")
        except ImportError:
            print("⚠️  OpenCV - Will be installed via pip")
        
        return dependencies
    
    def create_virtual_environment(self) -> bool:
        """Create Python virtual environment"""
        print(f"\n🏗️  Creating virtual environment at {self.venv_path}...")
        
        try:
            subprocess.run([self.python_executable, '-m', 'venv', str(self.venv_path)], 
                          check=True)
            print("✅ Virtual environment created")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to create virtual environment: {e}")
            return False
    
    def get_venv_python(self) -> str:
        """Get path to virtual environment Python executable"""
        if sys.platform == "win32":
            return str(self.venv_path / "Scripts" / "python.exe")
        else:
            return str(self.venv_path / "bin" / "python")
    
    def install_requirements(self) -> bool:
        """Install Python requirements"""
        print("\n📦 Installing Python packages...")
        
        venv_python = self.get_venv_python()
        requirements_file = self.project_root / "requirements.txt"
        
        if not requirements_file.exists():
            print(f"❌ Requirements file not found: {requirements_file}")
            return False
        
        try:
            # Upgrade pip first
            print("📦 Upgrading pip...")
            subprocess.run([venv_python, '-m', 'pip', 'install', '--upgrade', 'pip'], 
                          check=True)
            
            # Install requirements
            print("📦 Installing packages from requirements.txt...")
            subprocess.run([venv_python, '-m', 'pip', 'install', '-r', str(requirements_file)], 
                          check=True)
            
            print("✅ All packages installed successfully")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install requirements: {e}")
            return False
    
    def setup_directories(self) -> bool:
        """Create necessary directories"""
        print("\n📁 Setting up directories...")
        
        directories = [
            "data/known_faces",
            "data/unknown_faces", 
            "logs",
            "models",
            "backups"
        ]
        
        try:
            for dir_path in directories:
                full_path = self.project_root / dir_path
                full_path.mkdir(parents=True, exist_ok=True)
                print(f"✅ Created: {dir_path}")
            
            return True
            
        except Exception as e:
            print(f"❌ Failed to create directories: {e}")
            return False
    
    def setup_configuration(self) -> bool:
        """Setup configuration files"""
        print("\n⚙️  Setting up configuration...")
        
        config_file = self.project_root / "config" / "config.yaml"
        
        if config_file.exists():
            print("✅ Configuration file already exists")
            return True
        
        # Configuration is already created during project restructuring
        if config_file.exists():
            print("✅ Configuration file created")
            return True
        else:
            print("⚠️  Configuration file not found, will use defaults")
            return True
    
    def download_pretrained_model(self) -> bool:
        """Download pretrained model"""
        print("\n🤖 Setting up face recognition model...")
        
        try:
            # Import here to avoid issues if packages aren't installed yet
            venv_python = self.get_venv_python()
            
            # Run model downloader
            result = subprocess.run([
                venv_python, 
                str(self.project_root / "utils" / "model_downloader.py"),
                "--download-default",
                "--models-dir", str(self.project_root / "models")
            ], capture_output=True, text=True)
            
            if result.returncode == 0:
                print("✅ Pretrained model downloaded")
                return True
            else:
                print("⚠️  Could not download pretrained model")
                print("   You can download it later using:")
                print("   python utils/model_downloader.py --download-default")
                return True  # Not critical for setup
                
        except Exception as e:
            print(f"⚠️  Model download failed: {e}")
            print("   You can download it later manually")
            return True  # Not critical for setup
    
    def create_sample_data(self) -> bool:
        """Create sample data and instructions"""
        print("\n📋 Creating sample data and instructions...")
        
        try:
            # Create README for face data
            face_readme = self.project_root / "data" / "known_faces" / "README.txt"
            with open(face_readme, 'w') as f:
                f.write("""CARA MENAMBAH DATA WAJAH JEMAAT
================================

1. Buat folder dengan nama lengkap orang tersebut:
   contoh: "John_Doe" atau "Maria_Sari"

2. Masukkan 5-10 foto wajah yang jelas ke dalam folder tersebut
   - Format: .jpg, .jpeg, .png
   - Resolusi minimal: 200x200 pixel
   - Wajah harus terlihat jelas dan tidak tertutup

3. Jalankan perintah untuk menambah ke database:
   python manage_db.py add-person "John Doe" --email "john@gki.org" --department "IT"
   python manage_db.py add-faces "John Doe" "data/known_faces/John_Doe"

Contoh struktur folder:
data/known_faces/
├── John_Doe/
│   ├── photo1.jpg
│   ├── photo2.jpg
│   └── photo3.jpg
└── Maria_Sari/
    ├── foto1.jpg
    └── foto2.jpg
""")
            
            # Create startup script
            if sys.platform == "win32":
                startup_script = self.project_root / "start_attendance.bat"
                with open(startup_script, 'w') as f:
                    f.write(f"""@echo off
echo Starting GKI Attendance System...
"{self.get_venv_python()}" main.py
pause
""")
            else:
                startup_script = self.project_root / "start_attendance.sh"
                with open(startup_script, 'w') as f:
                    f.write(f"""#!/bin/bash
echo "Starting GKI Attendance System..."
"{self.get_venv_python()}" main.py
""")
                os.chmod(startup_script, 0o755)
            
            print("✅ Sample data and startup script created")
            return True
            
        except Exception as e:
            print(f"❌ Failed to create sample data: {e}")
            return False
    
    def test_installation(self) -> bool:
        """Test the installation"""
        print("\n🧪 Testing installation...")
        
        try:
            venv_python = self.get_venv_python()
            
            # Test imports
            test_script = """
import sys
try:
    import cv2
    import torch
    import numpy as np
    import yaml
    print("✅ All core packages imported successfully")
    print(f"OpenCV: {cv2.__version__}")
    print(f"PyTorch: {torch.__version__}")
    sys.exit(0)
except ImportError as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)
"""
            
            result = subprocess.run([venv_python, '-c', test_script], 
                                  capture_output=True, text=True)
            
            print(result.stdout)
            
            if result.returncode == 0:
                return True
            else:
                print(result.stderr)
                return False
                
        except Exception as e:
            print(f"❌ Test failed: {e}")
            return False
    
    def print_next_steps(self):
        """Print next steps after setup"""
        print("\n" + "="*60)
        print("🎉 SETUP COMPLETED!")
        print("="*60)
        print()
        print("📋 LANGKAH SELANJUTNYA:")
        print()
        print("1. Tambah data wajah jemaat:")
        print(f"   python manage_db.py add-person \"John Doe\" --email john@gki.org")
        print(f"   python manage_db.py add-faces \"John Doe\" data/known_faces/John_Doe/")
        print()
        print("2. Jalankan sistem presensi:")
        if sys.platform == "win32":
            print("   start_attendance.bat")
        else:
            print("   ./start_attendance.sh")
        print("   atau: python main.py")
        print()
        print("3. Kelola database:")
        print("   python manage_db.py --help")
        print()
        print("4. Download model (jika belum berhasil):")
        print("   python utils/model_downloader.py --download-default")
        print()
        print("📚 File konfigurasi: config/config.yaml")
        print("📝 Log sistem: logs/attendance.log")
        print("💾 Database: data/attendance.db")
        print()
        print("="*60)
    
    def run_setup(self) -> bool:
        """Run complete setup process"""
        self.print_banner()
        
        steps = [
            ("Python Version Check", self.check_python_version),
            ("System Dependencies", lambda: self.check_system_dependencies() is not None),
            ("Virtual Environment", self.create_virtual_environment),
            ("Python Packages", self.install_requirements),
            ("Directory Structure", self.setup_directories),
            ("Configuration", self.setup_configuration),
            ("Pretrained Model", self.download_pretrained_model),
            ("Sample Data", self.create_sample_data),
            ("Installation Test", self.test_installation)
        ]
        
        failed_steps = []
        
        for step_name, step_func in steps:
            print(f"\n{'='*20} {step_name} {'='*20}")
            
            try:
                success = step_func()
                if not success:
                    failed_steps.append(step_name)
            except Exception as e:
                print(f"❌ {step_name} failed: {e}")
                failed_steps.append(step_name)
        
        if failed_steps:
            print(f"\n⚠️  Some steps failed: {', '.join(failed_steps)}")
            print("The system may still work, but some features might be limited.")
        
        self.print_next_steps()
        
        return len(failed_steps) == 0


def main():
    """Main setup function"""
    setup = AttendanceSystemSetup()
    
    try:
        success = setup.run_setup()
        
        if success:
            print("\n🎉 Setup completed successfully!")
            sys.exit(0)
        else:
            print("\n⚠️  Setup completed with some issues. Check the output above.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\n❌ Setup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Setup failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()