# Data Preprocessing - Tugas Minggu ke-3
## Mata Kuliah: Data Mining

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-1.3+-green.svg)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.21+-red.svg)](https://numpy.org/)

---

## 📋 Deskripsi

Repository ini berisi implementasi preprocessing data untuk tiga kasus berbeda sebagai tugas Minggu ke-3 mata kuliah Data Mining. Preprocessing data merupakan tahap krusial dalam pipeline data mining untuk mempersiapkan data mentah menjadi data yang siap dianalisis.

---

## 🎯 Tujuan Pembelajaran

1. Memahami pentingnya preprocessing data dalam Data Mining
2. Menangani missing values dengan berbagai strategi
3. Melakukan encoding data kategorikal
4. Membagi dataset menjadi training dan testing set
5. Melakukan feature scaling untuk normalisasi data
6. Mengimplementasikan preprocessing menggunakan Python dan scikit-learn

---

## 📊 Dataset

### **Soal 1: Student Performance Dataset**
Dataset performa mahasiswa dengan informasi:
- **Fitur**: Gender, Age, City, Study_Hours, Attendance
- **Label**: Grade (A, B, C)
- **Jumlah Sampel**: 8 mahasiswa
- **Missing Values**: Ada pada Gender, Age, City, Study_Hours, Attendance

### **Soal 2: Customer Purchase Dataset**
Dataset pembelian pelanggan:
- **Fitur**: Country, Age, Salary
- **Label**: Purchased (Yes, No)
- **Jumlah Sampel**: 10 pelanggan
- **Missing Values**: Ada pada Age dan Salary

### **Soal 3: Nilai Ekspor Pertanian BPS 2025**
Dataset ekspor pertanian Indonesia dari Badan Pusat Statistik:
- **Sumber**: [BPS - Nilai Ekspor Bulanan Hasil Pertanian](https://www.bps.go.id/id/statistics-table/2/MjMxMCMy/)
- **Fitur**: Komoditas, Bulan, Nilai_Ekspor_Juta_USD, Total_Tahunan
- **Label**: Kategori_Ekspor (Tinggi, Sedang, Rendah)
- **Jumlah Sampel**: 98 data (14 komoditas × 7 bulan)
- **Komoditas**: Kopi, Kakao, Lada, Teh, Sayur-sayuran, dll.
- **Periode**: Januari - Juli 2025

---

## 🛠️ Tahapan Preprocessing

### 1. **Import Library**
```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
```

### 2. **Handling Missing Values**
- **Strategi Numerik**: Mean (rata-rata)
- **Strategi Kategorikal**: Most Frequent (modus)
- **Library**: `SimpleImputer` dari scikit-learn

### 3. **Encoding Data Kategorikal**
- **OneHotEncoder**: Untuk fitur kategorikal (Country, Gender, Komoditas, dll.)
- **LabelEncoder**: Untuk label/target variable
- **ColumnTransformer**: Untuk menerapkan transformasi ke kolom tertentu

### 4. **Splitting Dataset**
- **Training Set**: 75-80% data
- **Test Set**: 20-25% data
- **Stratified Sampling**: Untuk menjaga distribusi kelas (Soal 3)
- **Random State**: Untuk reproducibility

### 5. **Feature Scaling**
- **StandardScaler**: Normalisasi dengan mean=0, std=1
- **MinMaxScaler**: Scaling ke range [0, 1]

---

## 📦 Instalasi

### Prerequisites
Pastikan Python 3.8+ sudah terinstall di sistem Anda.

### Install Dependencies
```bash
pip install numpy pandas scikit-learn
```

atau menggunakan requirements.txt:
```bash
pip install -r requirements.txt
```

---

## 🚀 Cara Menjalankan

### Menjalankan Semua Soal
```bash
python preprocessing.py
```

Script akan otomatis:
1. Membuat dataset untuk ketiga soal
2. Melakukan preprocessing lengkap
3. Menampilkan hasil di console
4. Menyimpan file output

---

## 📁 Struktur File

```
📦 data-preprocessing-assignment/
├── 📄 preprocessing.py                      # Script utama
├── 📄 README.md                             # Dokumentasi
├── 📄 requirements.txt                      # Dependencies
│
├── 📊 Dataset CSV
│   ├── student_data.csv                     # Soal 1
│   ├── customer_purchase.csv                # Soal 2
│   └── ekspor_pertanian_bps_2025.csv        # Soal 3
│
├── 💾 Preprocessed Data (NumPy)
│   ├── soal2_X_train.npy                    # Soal 2 - Training features
│   ├── soal2_X_test.npy                     # Soal 2 - Testing features
│   ├── soal2_y_train.npy                    # Soal 2 - Training labels
│   ├── soal2_y_test.npy                     # Soal 2 - Testing labels
│   ├── soal3_X_train.npy                    # Soal 3 - Training features
│   ├── soal3_X_test.npy                     # Soal 3 - Testing features
│   ├── soal3_y_train.npy                    # Soal 3 - Training labels
│   └── soal3_y_test.npy                     # Soal 3 - Testing labels
│
└── 🔧 Model Artifacts (Pickle)
    ├── soal3_scaler.pkl                     # StandardScaler model
    └── soal3_label_encoder.pkl              # LabelEncoder model
```

---

## 📈 Output & Results

### Soal 1: Student Performance
- **Shape X_train**: (6, 9)
- **Shape X_test**: (2, 9)
- **Classes**: 3 (A, B, C)

### Soal 2: Customer Purchase
- **Shape X_train**: (8, 5)
- **Shape X_test**: (2, 5)
- **Classes**: 2 (No, Yes)

### Soal 3: Ekspor Pertanian BPS
- **Total Samples**: 98
- **Shape X_train**: (78, 23)
- **Shape X_test**: (20, 23)
- **Classes**: 3 (Tinggi, Sedang, Rendah)
- **Top Komoditas**: Kopi ($1,342.4 Juta USD)

---

## 📊 Insights Data Ekspor Pertanian

### Top 5 Komoditas Ekspor 2025:
1. ☕ **Kopi**: $1,342.4 Juta USD
2. 📦 **Lainnya**: $889.2 Juta USD
3. 🍎 **Buah-buahan Tahunan**: $461.7 Juta USD
4. 🌿 **Tanaman Obat & Rempah**: $371.0 Juta USD
5. 🪺 **Sarang Burung**: $260.1 Juta USD

### Distribusi Kategori Ekspor:
- **Tinggi** (>$50M): ~30%
- **Sedang** ($10-50M): ~40%
- **Rendah** (<$10M): ~30%

---

## 🔍 Penjelasan Kode

### Handling Missing Values
```python
# Untuk data numerik
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
X[:, [1, 2]] = imputer.fit_transform(X[:, [1, 2]])

# Untuk data kategorikal
imputer = SimpleImputer(missing_values=np.nan, strategy='most_frequent')
X[:, [0]] = imputer.fit_transform(X[:, [0]])
```

### Encoding Kategorikal
```python
# OneHotEncoder untuk features
ct = ColumnTransformer(
    transformers=[
        ('encoder', OneHotEncoder(), [0])
    ],
    remainder='passthrough'
)
X = ct.fit_transform(X)

# LabelEncoder untuk target
le = LabelEncoder()
y = le.fit_transform(y)
```

### Feature Scaling
```python
# StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

---

## 📚 Referensi

1. Jiawei Han, Micheline Kamber, Jian Pei. **Data Mining: Concepts and Techniques** – 3rd ed, Elsevier, 2012.
2. Ian H. Witten, Frank Eibe, Mark A. Hall. **Data Mining: Practical Machine Learning Tools and Techniques** 4th Edition, Elsevier, 2017.
3. Scikit-learn Documentation: [https://scikit-learn.org/](https://scikit-learn.org/)
4. BPS - Badan Pusat Statistik: [https://www.bps.go.id/](https://www.bps.go.id/)

---

## 👨‍💻 Author

**Nama Mahasiswa**: Alvin Mufidha Ahmad  
**NIM**: A11.2020.13071
**Mata Kuliah**: Data Mining  
**Dosen Pengampu**: Junta Zeniarja, M.Kom  
**Program Studi**: Teknik Informatika - S1  

---

## 📝 Catatan Tambahan

### Tips Preprocessing:
- ✅ Selalu cek missing values sebelum modeling
- ✅ Gunakan strategi yang sesuai untuk tipe data
- ✅ Fit scaler hanya di training set, transform di test set
- ✅ Simpan model artifacts (scaler, encoder) untuk deployment
- ✅ Lakukan exploratory data analysis (EDA) terlebih dahulu

### Common Issues:
- ⚠️ **ValueError**: Pastikan semua missing values sudah ditangani
- ⚠️ **Shape Mismatch**: Cek dimensi array setelah encoding
- ⚠️ **Data Leakage**: Jangan fit scaler di seluruh dataset


---

## 📄 License

This project is created for educational purposes as part of Data Mining coursework.

---

## ⭐ Acknowledgments

Terima kasih kepada:
- Bapak Junta Zeniarja, M.Kom sebagai dosen pengampu
- BPS (Badan Pusat Statistik) untuk data ekspor pertanian
- Scikit-learn team untuk library yang luar biasa
- Komunitas Data Science Indonesia

---

**⚡ Happy Data Mining! ⚡**