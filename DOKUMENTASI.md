# 📋 Sistem Presensi GKI Karawaci - Panduan Lengkap

## 🎯 Tentang Sistem

Sistem presensi otomatis menggunakan teknologi face recognition untuk GKI Karawaci. Sistem ini dapat mengenali wajah jemaat secara real-time dan mencatat kehadiran mereka secara otomatis.

### ✨ Fitur Utama
- ✅ Deteksi dan pengenalan wajah real-time
- 📊 Pencatatan presensi otomatis dengan timestamp
- 🗄️ Database SQLite untuk penyimpanan data
- 📈 Statistik kehadiran dan laporan
- 🔧 Tools manajemen database
- 🎯 Optimisasi threshold otomatis

---

## 🚀 Instalasi dan Setup

### 1. Persiapan Virtual Environment

```bash
# Buat virtual environment
python3 -m venv venv

# Aktivasi virtual environment
source venv/bin/activate  # Linux/Mac
# atau
venv\Scripts\activate     # Windows

# Upgrade pip
pip install --upgrade pip
```

### 2. Install Dependencies

```bash
# Install semua dependencies
pip install -r requirements.txt

# Atau install manual:
pip install opencv-python torch torchvision numpy Pillow PyYAML sqlite3
```

### 3. Setup Model Weights (PENTING!)

```bash
# Buat model weights yang konsisten
python model_persistence.py
```

**Output yang diharapkan:**
```
=== Model Persistence System ===
No existing model found. Creating new model...
Creating initial model with fixed weights...
Model saved to: models/mobilefacenet_weights.pth
Initial model created and saved successfully!
```

### 4. Inisialisasi Database

```bash
# Buat database baru (jika belum ada)
python create_database.py
```

---

## 📖 Panduan Penggunaan

### 🎥 Menjalankan Sistem Utama

```bash
# Aktivasi venv terlebih dahulu
source venv/bin/activate

# Jalankan sistem presensi
python main.py
```

**Kontrol Sistem:**
- **`q`** = Keluar dari sistem
- **`s`** = Simpan wajah tidak dikenal sebagai orang baru
- **`c`** = Capture foto untuk training
- **`ESC`** = Keluar

### 👤 Manajemen Data Jemaat

#### Menambah Jemaat Baru
```bash
# Tambah person baru
python manage_db.py add-person "Nama Jemaat"

# Tambah foto wajah untuk person
python manage_db.py add-faces "Nama Jemaat" path/to/foto.jpg

# Atau gunakan face capture tool
python face_capture.py
```

#### Melihat Data Jemaat
```bash
# Lihat semua jemaat
python manage_db.py list-people

# Lihat statistik database
python manage_db.py stats

# Lihat riwayat kehadiran
python manage_db.py attendance
```

#### Export Data
```bash
# Export ke CSV
python manage_db.py export

# Backup database
python manage_db.py backup
```

### 🔧 Tools Pemeliharaan

#### Optimisasi Threshold
```bash
# Analisis dan optimisasi threshold
python threshold_analysis.py
```

#### Membersihkan Data
```bash
# Menu pembersihan interaktif
python clear_data.py
```

**Pilihan pembersihan:**
1. Clear attendance records only (keep people)
2. Clear unknown faces only  
3. Clear all people and embeddings
4. Clear log files
5. **TOTAL RESET** - Clear everything!

---

## 📁 Struktur File dan Folder

```
sistem-presensi-gki/
├── 📄 main.py              # Aplikasi utama
├── 📄 model_persistence.py # Setup model weights
├── 📄 manage_db.py         # Manajemen database
├── 📄 face_capture.py      # Capture foto wajah
├── 📄 clear_data.py        # Pembersihan data
├── 📄 threshold_analysis.py# Optimisasi threshold
│
├── 📁 config/
│   └── config.yaml         # Konfigurasi sistem
│
├── 📁 data/
│   ├── attendance.db       # Database SQLite
│   ├── known_faces/        # Foto jemaat terdaftar
│   └── unknown_faces/      # Foto wajah tidak dikenal
│
├── 📁 models/
│   ├── mobilefacenet_weights.pth # Model weights
│   └── model_info.txt      # Info model
│
├── 📁 src/
│   ├── config.py          # Konfigurasi
│   ├── database.py        # Database operations
│   ├── face_detection.py  # Deteksi wajah
│   ├── models.py          # Model MobileFaceNet
│   └── logger.py          # Logging system
│
├── 📁 logs/               # File log sistem
├── 📁 backups/           # Backup database
└── 📁 venv/              # Virtual environment
```

---

## ⚙️ Konfigurasi

Edit file `config/config.yaml`:

```yaml
# Pengaturan Model
model:
  similarity_threshold: 0.094  # Threshold pengenalan (0.0-1.0)
  
# Pengaturan Camera
camera:
  device_id: 0              # ID kamera (0 = default)
  width: 640               # Lebar frame
  height: 480              # Tinggi frame
  
# Pengaturan Face Detection
face_detection:
  min_face_size: 50        # Ukuran minimum wajah (pixel)
  scale_factor: 1.1        # Faktor skala deteksi
```

---

## 🔄 Workflow Penggunaan Harian

### Setup Awal (Sekali saja)
1. ✅ Install dependencies
2. ✅ Setup model weights
3. ✅ Inisialisasi database
4. ✅ Register jemaat pertama

### Persiapan Ibadah
1. 🔌 Aktivasi virtual environment: `source venv/bin/activate`
2. 📹 Jalankan sistem: `python main.py`
3. 🎯 Test recognition dengan wajah yang sudah terdaftar

### Selama Ibadah
- 👥 Sistem otomatis detect dan recognize wajah
- ✅ Kehadiran tercatat otomatis dengan timestamp
- ❓ Wajah tidak dikenal akan ditampilkan sebagai "Unknown"
- 💾 Tekan `s` untuk simpan wajah baru
- 🚪 Tekan `q` untuk keluar

### Setelah Ibadah
1. 📊 Lihat statistik: `python manage_db.py stats`
2. 📋 Export laporan: `python manage_db.py export`
3. 🗃️ Backup data: `python manage_db.py backup`

---

## 🛠️ Troubleshooting

### ❌ Error "Model weights inconsistent"
**Solusi:**
```bash
python model_persistence.py
python clear_data.py  # Pilih option 3 atau 5
```

### ❌ Error "No module named 'torch'"
**Solusi:**
```bash
source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### ❌ Wajah tidak dikenali padahal sudah terdaftar
**Solusi:**
1. Cek threshold: `python threshold_analysis.py`
2. Tambah lebih banyak foto wajah
3. Pastikan pencahayaan memadai
4. Pastikan ukuran wajah minimal 50px

### ❌ Database error
**Solusi:**
```bash
python create_database.py  # Recreate database
```

### ❌ Camera tidak terdeteksi
**Solusi:**
1. Cek kamera terhubung
2. Edit `config/config.yaml` → ubah `device_id`
3. Test dengan aplikasi kamera lain

---

## 📈 Tips Optimasi

### 🎯 Akurasi Recognition
- Daftarkan 3-5 foto per orang dari berbagai sudut
- Pastikan pencahayaan baik dan merata
- Hindari foto blur atau resolusi rendah
- Update threshold sesuai kondisi lingkungan

### ⚡ Performance
- Gunakan resolusi kamera yang sesuai (640x480 recommended)
- Tutup aplikasi lain yang menggunakan kamera
- Monitor penggunaan CPU/Memory

### 🔐 Data Security
- Backup database secara rutin
- Simpan backup di lokasi yang aman
- Encrypt sensitive data jika diperlukan

---

## 📞 Support

Untuk pertanyaan dan dukungan teknis:
- 📧 Contact: Admin IT GKI Karawaci
- 📁 Documentation: Lihat file README.md
- 🐛 Issues: Laporkan bug melalui sistem internal

---

## 🔄 Update dan Maintenance

### Update Rutin
```bash
# Update dependencies
pip install --upgrade -r requirements.txt

# Backup sebelum update
python manage_db.py backup
```

### Maintenance Database
```bash
# Cek statistik rutin
python manage_db.py stats

# Bersihkan unknown faces lama
python clear_data.py  # Pilih option 2
```

---

## 📋 Checklist Implementasi

### ✅ Setup Awal
- [ ] Virtual environment dibuat
- [ ] Dependencies terinstall
- [ ] Model weights tersimpan
- [ ] Database terinisialisasi
- [ ] Konfigurasi disesuaikan

### ✅ Testing
- [ ] Kamera berfungsi
- [ ] Face detection aktif
- [ ] Registration wajah berhasil
- [ ] Recognition akurat
- [ ] Database menyimpan data

### ✅ Production Ready
- [ ] Threshold dioptimasi
- [ ] Jemaat utama terdaftar
- [ ] Backup system setup
- [ ] User training selesai
- [ ] Dokumentasi tersedia

---

*Dokumentasi ini dibuat untuk memastikan sistem presensi GKI Karawaci dapat digunakan dengan optimal dan mudah dipelihara.*