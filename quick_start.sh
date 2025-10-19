#!/bin/bash

# 🏃‍♂️ Quick Start - Sistem Presensi GKI Karawaci

echo "🏃‍♂️ Quick Start - Sistem Presensi GKI Karawaci"
echo "=============================================="

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_step() {
    echo -e "${BLUE}➡️  $1${NC}"
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment belum ada!"
    echo "🔧 Jalankan setup terlebih dahulu:"
    echo "   ./setup.sh"
    exit 1
fi

print_step "Aktivasi virtual environment..."
source venv/bin/activate
print_success "Virtual environment aktif"

print_step "Memeriksa dependencies..."
python -c "import torch, cv2, numpy" 2>/dev/null
if [ $? -eq 0 ]; then
    print_success "Dependencies OK"
else
    print_warning "Installing missing dependencies..."
    pip install opencv-python torch torchvision numpy Pillow PyYAML
fi

print_step "Memeriksa model weights..."
if [ -f "models/mobilefacenet_weights.pth" ]; then
    print_success "Model weights OK"
else
    print_warning "Creating model weights..."
    python model_persistence.py
fi

print_step "Memeriksa database..."
if [ -f "data/attendance.db" ]; then
    print_success "Database OK"
else
    print_warning "Creating database..."
    python create_database.py
fi

echo ""
echo "🎯 SISTEM SIAP!"
echo "==============="
echo ""
echo "📋 MENU PILIHAN:"
echo "1. 🎥 Jalankan sistem presensi utama"
echo "2. 👤 Tambah jemaat baru"
echo "3. 📊 Lihat statistik database"
echo "4. 🔧 Manajemen database"
echo "5. 📖 Buka dokumentasi"
echo "0. ❌ Keluar"
echo ""

while true; do
    read -p "Pilih menu (0-5): " choice
    case $choice in
        1)
            echo "🎥 Menjalankan sistem presensi..."
            echo "Kontrol: q=keluar, s=simpan unknown, c=capture"
            python main.py
            break
            ;;
        2)
            read -p "Masukkan nama jemaat: " name
            if [ ! -z "$name" ]; then
                python manage_db.py add-person "$name"
                echo "💡 Tips: Gunakan 'python face_capture.py' untuk menambah foto"
            else
                echo "❌ Nama tidak boleh kosong"
            fi
            ;;
        3)
            echo "📊 Statistik Database:"
            python manage_db.py stats
            echo ""
            python manage_db.py list-people
            ;;
        4)
            echo "🔧 Database Management Tools:"
            echo "python manage_db.py --help"
            python manage_db.py --help
            ;;
        5)
            echo "📖 Membuka dokumentasi..."
            if command -v code &> /dev/null; then
                code DOKUMENTASI.md
            elif command -v nano &> /dev/null; then
                nano DOKUMENTASI.md
            else
                cat DOKUMENTASI.md
            fi
            ;;
        0)
            echo "👋 Sampai jumpa!"
            break
            ;;
        *)
            echo "❌ Pilihan tidak valid. Masukkan 0-5."
            ;;
    esac
    echo ""
done