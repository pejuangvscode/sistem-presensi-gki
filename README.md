# 🏛️ Sistem Presensi GKI Karawaci

# 🏛️ Sistem Presensi GKI Karawaci

Sistem presensi otomatis menggunakan teknologi face recognition untuk GKI Karawaci.

## 🚀 Quick Start

### Setup Otomatis (Direkomendasikan)
```bash
# Clone/download project
cd sistem-presensi-gki

# Jalankan setup otomatis
./setup.sh

# Quick start setelah setup
./quick_start.sh
```

### Setup Manual
```bash
# 1. Buat virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Setup model weights (PENTING!)
python model_persistence.py

# 4. Inisialisasi database
python create_database.py

# 5. Jalankan sistem
python main.py
```

## 📖 Dokumentasi Lengkap

📋 **[BACA DOKUMENTASI LENGKAP](DOKUMENTASI.md)** - Panduan detail penggunaan sistem Sistem ini menggunakan deep learning model MobileFaceNet untuk pengenalan wajah yang akurat dan cepat.

## ✨ Fitur Utama

- **🤖 Face Recognition Canggih**: Menggunakan MobileFaceNet dengan akurasi 99%+
- **📊 Database Management**: SQLite database dengan sistem backup otomatis
- **🔧 Konfigurasi Fleksibel**: YAML-based configuration yang mudah disesuaikan
- **📱 Multi-Platform**: Mendukung Raspberry Pi, Windows, macOS, dan Linux
- **📈 Real-time Monitoring**: Live FPS counter dan statistik presensi
- **🔍 Unknown Face Collection**: Otomatis mengumpulkan wajah tidak dikenal
- **📝 Comprehensive Logging**: System event logging dan attendance tracking
- **⚡ Performance Optimized**: Optimasi untuk perangkat edge computing

## 🚀 Quick Start

### 1. Instalasi Otomatis

```bash
# Clone repository
git clone <repository-url>
cd sistem-presensi-gki

# Jalankan setup otomatis (RECOMMENDED)
python3 setup.py
```

Setup otomatis akan:
- ✅ Menginstall semua dependencies Python
- ✅ Membuat virtual environment
- ✅ Mengunduh pretrained model
- ✅ Membuat struktur direktori
- ✅ Mengkonfigurasi sistem
- ✅ Menjalankan test instalasi

### 2. Menjalankan Sistem

```bash
# Menggunakan startup script (RECOMMENDED)
./start_attendance.sh

# Atau manual dengan virtual environment
source venv/bin/activate
python main.py
```

### 3. Menambahkan Data Jemaat

```bash
# Aktifkan virtual environment
source venv/bin/activate

# Tambah person baru
python manage_db.py add-person "Nama Jemaat" --phone "08123456789" --email "email@example.com"

# Tambah foto wajah (multiple photos recommended)
python manage_db.py add-faces "Nama Jemaat" path/to/photos/

# Lihat daftar semua jemaat
python manage_db.py list-people

# Lihat laporan presensi
python manage_db.py attendance-report --days 7
```

## 📁 Struktur Project

```
sistem-presensi-gki/
├── 📄 main.py                 # Aplikasi utama
├── 📄 setup.py               # Setup otomatis sistem
├── 📄 manage_db.py           # CLI untuk manage database
├── 📄 start_attendance.sh    # Script startup
├── 📄 requirements.txt       # Python dependencies
├── 📄 README.md             # Dokumentasi ini
├── 📂 src/                  # Source code modules
│   ├── 📄 config.py         # Configuration management
│   ├── 📄 database.py       # Database operations
│   ├── 📄 models.py         # MobileFaceNet implementation
│   ├── 📄 face_detection.py # Face detection backends
│   └── 📄 logger.py         # Logging system
├── 📂 config/               # Configuration files
│   └── 📄 config.yaml       # Main configuration
├── 📂 data/                 # Data storage
│   ├── 📂 known_faces/      # Jemaat face photos
│   └── 📂 unknown_faces/    # Unknown faces collected
├── 📂 models/               # AI models
├── 📂 logs/                 # System logs
├── 📂 backups/              # Database backups
├── 📂 utils/                # Utility modules
└── 📂 venv/                 # Virtual environment
```

## ⚙️ Konfigurasi

Edit file `config/config.yaml` untuk menyesuaikan pengaturan:

```yaml
# Camera settings
camera:
  source: 0                    # 0 untuk webcam, atau path video file
  resolution: [640, 480]       # Resolusi camera

# Recognition settings  
recognition:
  threshold: 0.75             # Threshold pengenalan (0.0-1.0)
  embedding_size: 128         # Ukuran embedding vector

# Attendance settings
attendance:
  cooldown_minutes: 5         # Cooldown antar presensi (menit)

# UI settings
ui:
  window_title: "Sistem Presensi GKI Karawaci"
  show_fps: true
  box_colors:
    known_present: [0, 255, 0]    # Hijau - hadir
    known_cooldown: [255, 255, 0] # Kuning - cooldown
    unknown: [0, 0, 255]          # Merah - tidak dikenal
```

## 🎮 Controls Sistem

Saat sistem berjalan, gunakan keyboard controls:

- **Q**: Quit/Stop sistem
- **S**: Ambil screenshot
- **R**: Reload database (setelah menambah data baru)
- **P**: Pause/Resume sistem

## 📊 Database Management

### Menambah Jemaat Baru

```bash
# Tambah person dengan informasi lengkap
python manage_db.py add-person "John Doe" \
  --phone "08123456789" \
  --email "john@example.com" \
  --notes "Jemaat dewasa"
```

### Menambah Foto Wajah

```bash
# Dari direktori foto (akan proses semua file jpg/png)
python manage_db.py add-faces "John Doe" data/known_faces/john_doe/

# Dari file tunggal
python manage_db.py add-faces "John Doe" photo.jpg
```

### Melihat Laporan

```bash
# Laporan presensi 7 hari terakhir
python manage_db.py attendance-report --days 7

# Laporan detail per person
python manage_db.py person-detail "John Doe"

# Export ke CSV
python manage_db.py export-attendance report.csv --days 30
```

### Backup & Recovery

```bash
# Backup database
python manage_db.py backup

# Restore dari backup
python manage_db.py restore backups/backup_20241213_143022.db
```

## 🔧 Troubleshooting

### 1. Camera Issues

```bash
# Test camera access
python -c "import cv2; cap = cv2.VideoCapture(0); print('Camera OK' if cap.isOpened() else 'Camera Failed')"

# Untuk Raspberry Pi camera module
sudo raspi-config
# Enable Camera Interface
```

### 2. Performance Issues

```bash
# Monitor system resources
top
htop

# Untuk Raspberry Pi, turunkan resolusi di config.yaml:
camera:
  resolution: [320, 240]  # Lower resolution for better performance
```

### 3. Model Loading Issues

```bash
# Re-download model
python -c "from utils.model_downloader import ModelDownloader; ModelDownloader().download_default_model()"
```

### 4. Database Issues

```bash
# Check database integrity
python manage_db.py check-db

# Reset database (WARNING: akan hapus semua data)
python manage_db.py reset-db
```

## 🚀 Deployment untuk Production

### 1. Raspberry Pi Setup

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install system dependencies
sudo apt install -y python3-pip python3-venv git cmake

# Install OpenCV dependencies
sudo apt install -y libopencv-dev python3-opencv

# Clone dan setup
git clone <repository-url>
cd sistem-presensi-gki
python3 setup.py

# Setup autostart (optional)
sudo cp start_attendance.sh /usr/local/bin/
sudo chmod +x /usr/local/bin/start_attendance.sh
```

### 2. Service Setup (Systemd)

Buat service file untuk auto-start:

```bash
sudo nano /etc/systemd/system/gki-attendance.service
```

```ini
[Unit]
Description=GKI Karawaci Attendance System
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/sistem-presensi-gki
ExecStart=/home/pi/sistem-presensi-gki/start_attendance.sh
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable gki-attendance.service
sudo systemctl start gki-attendance.service
sudo systemctl status gki-attendance.service
```

### 3. Remote Monitoring

Setup SSH untuk remote access:

```bash
# Enable SSH
sudo systemctl enable ssh
sudo systemctl start ssh

# Check logs remotely
tail -f logs/attendance.log
tail -f logs/events.json
```

## 📈 Monitoring & Analytics

### Log Files

- `logs/attendance.log` - System operations log
- `logs/events.json` - Structured event data
- `logs/errors.log` - Error tracking

### Performance Metrics

```bash
# Monitor FPS dan performance
tail -f logs/attendance.log | grep "FPS\|Performance"

# Database statistics
python manage_db.py stats
```

### Data Export

```bash
# Export attendance untuk analysis
python manage_db.py export-attendance data_export.csv --days 30

# Export unknown faces untuk review
python manage_db.py export-unknown-faces unknown_export.json
```

## 🔒 Security & Privacy

- Semua data face embedding disimpan lokal (tidak ke cloud)
- Database SQLite dengan backup encryption (optional)
- Unknown faces collection dapat dinonaktifkan di config
- Logs dapat dikonfigurasi untuk compliance

## 🛠️ Development

### Requirements

- Python 3.8+ (tested on 3.9, 3.10, 3.11, 3.12)
- PyTorch 2.0+
- OpenCV 4.5+
- Minimum 4GB RAM (8GB recommended)
- GPU optional (CUDA support available)

### Contributing

1. Fork repository
2. Create feature branch
3. Add tests untuk fitur baru
4. Submit pull request

### API Documentation

Untuk integrasi dengan sistem lain, lihat `src/database.py` dan `src/models.py` untuk API reference.

## 📞 Support

Untuk support dan troubleshooting:

1. Check logs di `logs/` directory
2. Jalankan `python manage_db.py check-db` untuk diagnosis
3. Buat issue di repository dengan detail error logs

## 📄 License

Copyright (c) 2024 GKI Karawaci. All rights reserved.

---

**Sistem Presensi GKI Karawaci** - Powered by MobileFaceNet + PyTorch 🤖