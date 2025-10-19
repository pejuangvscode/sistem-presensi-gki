#!/bin/bash

# 🚀 Setup Script untuk Sistem Presensi GKI Karawaci
# Menjalankan instalasi dan konfigurasi otomatis

echo "🚀 Setup Sistem Presensi GKI Karawaci"
echo "====================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

# Check if Python3 is installed
if ! command -v python3 &> /dev/null; then
    print_error "Python3 tidak ditemukan. Install Python3 terlebih dahulu."
    exit 1
fi

print_status "Python3 ditemukan: $(python3 --version)"

# Step 1: Create virtual environment
print_info "Step 1: Membuat virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    print_status "Virtual environment dibuat"
else
    print_warning "Virtual environment sudah ada"
fi

# Step 2: Activate virtual environment
print_info "Step 2: Aktivasi virtual environment..."
source venv/bin/activate
print_status "Virtual environment diaktivasi"

# Step 3: Upgrade pip
print_info "Step 3: Upgrade pip..."
pip install --upgrade pip
print_status "Pip telah diupgrade"

# Step 4: Install requirements
print_info "Step 4: Install dependencies..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    print_status "Dependencies terinstall dari requirements.txt"
else
    print_info "Installing dependencies manual..."
    pip install opencv-python torch torchvision numpy Pillow PyYAML
    print_status "Dependencies terinstall manual"
fi

# Step 5: Create model weights
print_info "Step 5: Setup model weights..."
if [ -f "model_persistence.py" ]; then
    python model_persistence.py
    print_status "Model weights telah dibuat"
else
    print_error "model_persistence.py tidak ditemukan"
fi

# Step 6: Initialize database
print_info "Step 6: Inisialisasi database..."
if [ -f "create_database.py" ]; then
    python create_database.py
    print_status "Database telah diinisialisasi"
else
    print_error "create_database.py tidak ditemukan"
fi

# Step 7: Check configuration
print_info "Step 7: Memeriksa konfigurasi..."
if [ -f "config/config.yaml" ]; then
    print_status "File konfigurasi ditemukan"
else
    print_warning "File konfigurasi tidak ditemukan"
fi

# Step 8: Create necessary directories
print_info "Step 8: Membuat direktori yang diperlukan..."
mkdir -p data/known_faces data/unknown_faces logs backups
print_status "Direktori telah dibuat"

echo ""
echo "🎉 SETUP SELESAI!"
echo "=================="
print_status "Sistem presensi siap digunakan"
echo ""
print_info "Langkah selanjutnya:"
echo "1. Aktivasi venv: source venv/bin/activate"
echo "2. Jalankan sistem: python main.py"
echo "3. Register jemaat: python manage_db.py add-person \"Nama\""
echo "4. Baca dokumentasi: DOKUMENTASI.md"
echo ""
print_info "File penting:"
echo "- main.py           : Aplikasi utama"
echo "- manage_db.py      : Manajemen database"
echo "- face_capture.py   : Capture wajah"
echo "- DOKUMENTASI.md    : Panduan lengkap"
echo ""
print_warning "PENTING: Baca DOKUMENTASI.md untuk panduan lengkap!"

# Check if everything is ready
echo ""
print_info "Verifikasi setup..."

# Check venv
if [ -d "venv" ]; then
    print_status "✅ Virtual environment: OK"
else
    print_error "❌ Virtual environment: MISSING"
fi

# Check models
if [ -f "models/mobilefacenet_weights.pth" ]; then
    print_status "✅ Model weights: OK"
else
    print_error "❌ Model weights: MISSING"
fi

# Check database
if [ -f "data/attendance.db" ]; then
    print_status "✅ Database: OK"
else
    print_error "❌ Database: MISSING"
fi

# Check config
if [ -f "config/config.yaml" ]; then
    print_status "✅ Configuration: OK"
else
    print_error "❌ Configuration: MISSING"
fi

echo ""
print_info "Setup completed! Sistem siap digunakan."
print_warning "Jangan lupa aktivasi venv: source venv/bin/activate"