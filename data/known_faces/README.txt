CARA MENAMBAH DATA WAJAH JEMAAT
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
