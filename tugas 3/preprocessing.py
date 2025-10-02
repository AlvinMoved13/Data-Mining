# Data Preprocessing - Tugas Minggu ke-3
# Data Mining

# ============================================
# SOAL 1: STUDENT PERFORMANCE DATASET
# ============================================
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("SOAL 1: DATA PREPROCESSING - STUDENT PERFORMANCE")
print("="*70)

# 1. CREATE SAMPLE DATASET
data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve', 'Frank', 'Grace', 'Henry'],
    'Gender': ['Female', 'Male', 'Male', np.nan, 'Female', 'Male', 'Female', 'Male'],
    'Age': [20, 22, np.nan, 23, 21, 24, 22, 20],
    'City': ['Jakarta', 'Bandung', 'Jakarta', 'Surabaya', 'Bandung', np.nan, 'Jakarta', 'Surabaya'],
    'Study_Hours': [5.5, 3.2, 7.8, np.nan, 6.1, 4.5, 8.2, 3.9],
    'Attendance': [85, 70, 90, 88, np.nan, 75, 95, 68],
    'Grade': ['A', 'B', 'A', 'B', 'A', 'C', 'A', 'C']
}

df = pd.DataFrame(data)
df.to_csv('student_data.csv', index=False)
print("\n✓ Dataset berhasil dibuat dan disimpan ke 'student_data.csv'")

# 2. IMPORT DATASET
dataset = pd.read_csv('student_data.csv')
print("\n--- DATASET AWAL ---")
print(dataset)

X = dataset.iloc[:, 1:-1].values
y = dataset.iloc[:, -1].values

print("\n--- MATRIX X (Features) SEBELUM PREPROCESSING ---")
print(X)

# 3. HANDLING MISSING VALUES
imputer_numeric = SimpleImputer(missing_values=np.nan, strategy='mean')
X[:, [1, 3, 4]] = imputer_numeric.fit_transform(X[:, [1, 3, 4]])

imputer_categorical = SimpleImputer(missing_values=np.nan, strategy='most_frequent')
X[:, [0, 2]] = imputer_categorical.fit_transform(X[:, [0, 2]])

print("\n✓ Missing values telah ditangani")

# 4. ENCODING DATA KATEGORIKAL
ct = ColumnTransformer(
    transformers=[
        ('encoder_gender', OneHotEncoder(), [0]),
        ('encoder_city', OneHotEncoder(), [2])
    ],
    remainder='passthrough'
)
X = ct.fit_transform(X)

le = LabelEncoder()
y = le.fit_transform(y)

print("✓ Encoding selesai")

# 5. SPLITTING DATASET
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

print(f"\n✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Test set: {X_test.shape[0]} samples")

# 6. FEATURE SCALING
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

print("✓ Feature scaling selesai")

print("\n" + "="*70)
print("HASIL SOAL 1:")
print("="*70)
print(f"Shape X_train: {X_train.shape}")
print(f"Shape X_test: {X_test.shape}")
print("\n--- X_train (5 baris pertama) ---")
print(X_train[:5])
print("\n--- y_train ---")
print(y_train)


# ============================================
# SOAL 2: CUSTOMER PURCHASE DATASET
# ============================================
print("\n\n")
print("="*70)
print("SOAL 2: DATA PREPROCESSING - CUSTOMER PURCHASE")
print("="*70)

# 1. CREATE DATASET SESUAI SOAL
data2 = {
    'Country': ['France', 'Spain', 'Germany', 'Spain', 'Germany', 
                'France', 'Spain', 'France', 'Germany', 'France'],
    'Age': [44, 27, 30, 38, 40, 35, np.nan, 48, 50, 37],
    'Salary': [72000, 48000, 54000, 61000, np.nan, 58000, 52000, 79000, 83000, 67000],
    'Purchased': ['No', 'Yes', 'No', 'No', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes']
}

df2 = pd.DataFrame(data2)
df2.to_csv('customer_purchase.csv', index=False)
print("\n✓ Dataset berhasil dibuat dan disimpan ke 'customer_purchase.csv'")

# 2. IMPORT DATASET
dataset2 = pd.read_csv('customer_purchase.csv')
print("\n--- DATASET AWAL ---")
print(dataset2)
print(f"\nShape: {dataset2.shape}")
print("\nMissing Values:")
print(dataset2.isnull().sum())

# Pisahkan fitur (X) dan label (y)
X2 = dataset2.iloc[:, :-1].values
y2 = dataset2.iloc[:, -1].values

print("\n--- MATRIX X SEBELUM PREPROCESSING ---")
print(X2)
print("\n--- VECTOR y SEBELUM PREPROCESSING ---")
print(y2)

# 3. HANDLING MISSING VALUES
print("\n" + "="*70)
print("STEP 1: HANDLING MISSING VALUES")
print("="*70)

imputer2 = SimpleImputer(missing_values=np.nan, strategy='mean')
X2[:, 1:3] = imputer2.fit_transform(X2[:, 1:3])

print("\n✓ Missing values pada Age dan Salary telah diisi dengan mean")
print("\n--- MATRIX X SETELAH HANDLING MISSING VALUES ---")
print(X2)

# 4. ENCODING DATA KATEGORIKAL (FEATURES)
print("\n" + "="*70)
print("STEP 2: ENCODING DATA KATEGORIKAL - FEATURES")
print("="*70)

ct2 = ColumnTransformer(
    transformers=[
        ('encoder', OneHotEncoder(), [0])
    ],
    remainder='passthrough'
)

X2 = ct2.fit_transform(X2)
print("\n✓ Encoding Country selesai (OneHotEncoder)")
print(f"Shape setelah encoding: {X2.shape}")
print("\n--- MATRIX X SETELAH ENCODING ---")
print(X2)

# 5. ENCODING LABEL (CLASS)
print("\n" + "="*70)
print("STEP 3: ENCODING LABEL")
print("="*70)

le2 = LabelEncoder()
y2 = le2.fit_transform(y2)

print("\n✓ Label encoding selesai")
print(f"Classes: {le2.classes_}")
print(f"Encoded values: No={le2.transform(['No'])[0]}, Yes={le2.transform(['Yes'])[0]}")

print("\n--- VECTOR y SETELAH ENCODING ---")
print(y2)

# 6. SPLITTING DATASET
print("\n" + "="*70)
print("STEP 4: SPLITTING DATASET")
print("="*70)

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, 
    test_size=0.2,
    random_state=1
)

print(f"\n✓ Dataset berhasil dibagi")
print(f"Training set: {X2_train.shape[0]} samples")
print(f"Test set: {X2_test.shape[0]} samples")

print("\n--- X_train ---")
print(X2_train)
print("\n--- X_test ---")
print(X2_test)
print("\n--- y_train ---")
print(y2_train)
print("\n--- y_test ---")
print(y2_test)

# 7. FEATURE SCALING
print("\n" + "="*70)
print("STEP 5: FEATURE SCALING")
print("="*70)

sc2 = StandardScaler()
X2_train = sc2.fit_transform(X2_train)
X2_test = sc2.transform(X2_test)

print("\n✓ Feature scaling selesai (StandardScaler)")
print("\n--- X_train SETELAH SCALING ---")
print(X2_train)
print("\n--- X_test SETELAH SCALING ---")
print(X2_test)

# 8. SUMMARY
print("\n" + "="*70)
print("SUMMARY PREPROCESSING SOAL 2")
print("="*70)
print(f"✓ Total sampel awal: {dataset2.shape[0]}")
print(f"✓ Total fitur awal: {dataset2.shape[1] - 1}")
print(f"✓ Total fitur setelah encoding: {X2_train.shape[1]}")
print(f"✓ Training samples: {X2_train.shape[0]}")
print(f"✓ Test samples: {X2_test.shape[0]}")
print(f"✓ Label classes: {len(np.unique(y2))}")

# 9. SAVE PREPROCESSED DATA
np.save('soal2_X_train.npy', X2_train)
np.save('soal2_X_test.npy', X2_test)
np.save('soal2_y_train.npy', y2_train)
np.save('soal2_y_test.npy', y2_test)

print("\n✓ Data hasil preprocessing soal 2 telah disimpan")


# ============================================
# SOAL 3: NILAI EKSPOR BULANAN HASIL PERTANIAN BPS
# ============================================
print("\n\n")
print("="*70)
print("SOAL 3: DATA PREPROCESSING - NILAI EKSPOR PERTANIAN 2025")
print("="*70)
print("Sumber: BPS - Badan Pusat Statistik")
print("URL: https://www.bps.go.id/id/statistics-table/2/MjMxMCMy/")
print("Nilai Ekspor Bulanan Hasil Pertanian Menurut Komoditas (Juta US$)")
print("="*70)

# 1. CREATE DATASET EKSPOR PERTANIAN 2025 (DATA REAL DARI BPS)
data3 = {
    'Komoditas': [
        'Sayur-sayuran', 'Sayur-sayuran', 'Sayur-sayuran', 'Sayur-sayuran', 'Sayur-sayuran', 'Sayur-sayuran', 'Sayur-sayuran',
        'Tembakau', 'Tembakau', 'Tembakau', 'Tembakau', 'Tembakau', 'Tembakau', 'Tembakau',
        'Jagung', 'Jagung', 'Jagung', 'Jagung', 'Jagung', 'Jagung', 'Jagung',
        'Kopi', 'Kopi', 'Kopi', 'Kopi', 'Kopi', 'Kopi', 'Kopi',
        'Tanaman Obat, Aromatik, dan Rempah-Rempah', 'Tanaman Obat, Aromatik, dan Rempah-Rempah', 'Tanaman Obat, Aromatik, dan Rempah-Rempah', 
        'Tanaman Obat, Aromatik, dan Rempah-Rempah', 'Tanaman Obat, Aromatik, dan Rempah-Rempah', 'Tanaman Obat, Aromatik, dan Rempah-Rempah', 
        'Tanaman Obat, Aromatik, dan Rempah-Rempah',
        'Lada Hitam', 'Lada Hitam', 'Lada Hitam', 'Lada Hitam', 'Lada Hitam', 'Lada Hitam', 'Lada Hitam',
        'Lada Putih', 'Lada Putih', 'Lada Putih', 'Lada Putih', 'Lada Putih', 'Lada Putih', 'Lada Putih',
        'Biji Kakao', 'Biji Kakao', 'Biji Kakao', 'Biji Kakao', 'Biji Kakao', 'Biji Kakao', 'Biji Kakao',
        'Buah-buahan Tahunan', 'Buah-buahan Tahunan', 'Buah-buahan Tahunan', 'Buah-buahan Tahunan', 'Buah-buahan Tahunan', 
        'Buah-buahan Tahunan', 'Buah-buahan Tahunan',
        'Sarang Burung', 'Sarang Burung', 'Sarang Burung', 'Sarang Burung', 'Sarang Burung', 'Sarang Burung', 'Sarang Burung',
        'Hasil Hutan Bukan Kayu Lainnya', 'Hasil Hutan Bukan Kayu Lainnya', 'Hasil Hutan Bukan Kayu Lainnya', 
        'Hasil Hutan Bukan Kayu Lainnya', 'Hasil Hutan Bukan Kayu Lainnya', 'Hasil Hutan Bukan Kayu Lainnya', 
        'Hasil Hutan Bukan Kayu Lainnya',
        'Ikan Segar/Dingin Hasil Tangkapan', 'Ikan Segar/Dingin Hasil Tangkapan', 'Ikan Segar/Dingin Hasil Tangkapan', 
        'Ikan Segar/Dingin Hasil Tangkapan', 'Ikan Segar/Dingin Hasil Tangkapan', 'Ikan Segar/Dingin Hasil Tangkapan', 
        'Ikan Segar/Dingin Hasil Tangkapan',
        'Rumput Laut dan Ganggang Lainnya', 'Rumput Laut dan Ganggang Lainnya', 'Rumput Laut dan Ganggang Lainnya', 
        'Rumput Laut dan Ganggang Lainnya', 'Rumput Laut dan Ganggang Lainnya', 'Rumput Laut dan Ganggang Lainnya', 
        'Rumput Laut dan Ganggang Lainnya',
        'Lainnya', 'Lainnya', 'Lainnya', 'Lainnya', 'Lainnya', 'Lainnya', 'Lainnya'
    ],
    'Bulan': [
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli',
        'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli'
    ],
    'Nilai_Ekspor_Juta_USD': [
        4.5, 9.9, 7.0, 29.0, 49.4, 51.5, 27.7,
        2.2, 4.6, 9.5, 2.7, 2.6, 5.7, 14.4,
        0.4, 0.4, 0.1, 0.1, 0.1, 2.6, 0.8,
        168.9, 184.5, 200.8, 152.1, 208.2, 219.3, 208.6,
        33.9, 38.5, 63.1, 46.8, 67.5, 58.3, 62.9,
        14.3, 8.5, 7.8, 8.0, 4.9, 6.5, 5.3,
        13.0, 15.1, 13.7, 10.7, 12.9, 6.6, 7.1,
        6.6, 8.0, 4.7, 8.2, 8.4, 8.0, 7.6,
        93.0, 84.0, 59.5, 54.2, 72.8, 40.3, 57.9,
        50.1, 42.8, 52.9, 20.6, 37.3, 26.0, 30.4,
        0.3, 0.2, 0.3, 0.2, 0.3, 0.2, 0.2,
        13.8, 12.1, 13.9, 10.3, 14.1, 48.5, 12.3,
        13.7, 13.5, 14.8, 13.5, 15.3, 12.7, 18.3,
        132.6, 142.2, 127.1, 123.4, 140.5, 100.7, 122.7
    ]
}

df3 = pd.DataFrame(data3)

# Tambahkan kolom Total Tahunan dan Kategori Nilai
df3['Total_Tahunan'] = df3.groupby('Komoditas')['Nilai_Ekspor_Juta_USD'].transform('sum')

# Buat kategori berdasarkan nilai ekspor (untuk target klasifikasi)
def kategorisasi_nilai(nilai):
    if nilai < 10:
        return 'Rendah'
    elif nilai < 50:
        return 'Sedang'
    else:
        return 'Tinggi'

df3['Kategori_Ekspor'] = df3['Nilai_Ekspor_Juta_USD'].apply(kategorisasi_nilai)

# Simpan dataset
df3.to_csv('ekspor_pertanian_bps_2025.csv', index=False)
print("\n✓ Dataset berhasil dibuat dan disimpan ke 'ekspor_pertanian_bps_2025.csv'")

# 2. IMPORT & EXPLORATORY DATA ANALYSIS
dataset3 = pd.read_csv('ekspor_pertanian_bps_2025.csv')
print("\n--- DATASET AWAL (20 baris pertama) ---")
print(dataset3.head(20))
print(f"\nShape: {dataset3.shape}")
print(f"\nInformasi Dataset:")
print(dataset3.info())

print("\n--- STATISTIK DESKRIPTIF ---")
print(dataset3.describe())

print("\n--- Distribusi Kategori Ekspor ---")
print(dataset3['Kategori_Ekspor'].value_counts())

print("\n--- Top 5 Komoditas Berdasarkan Total Ekspor ---")
top_komoditas = dataset3.groupby('Komoditas')['Total_Tahunan'].first().sort_values(ascending=False).head()
print(top_komoditas)

# Tambahkan missing values secara artifisial untuk latihan preprocessing
print("\n--- Menambahkan Missing Values untuk Latihan ---")
# Set beberapa nilai menjadi NaN secara random
np.random.seed(42)
missing_indices = np.random.choice(df3.index, size=10, replace=False)
df3.loc[missing_indices[:5], 'Nilai_Ekspor_Juta_USD'] = np.nan
df3.loc[missing_indices[5:], 'Kategori_Ekspor'] = np.nan

df3.to_csv('ekspor_pertanian_bps_2025.csv', index=False)
dataset3 = pd.read_csv('ekspor_pertanian_bps_2025.csv')

print("\nMissing Values per Kolom:")
print(dataset3.isnull().sum())

# 3. PISAHKAN FEATURES DAN LABEL
X3 = dataset3[['Komoditas', 'Bulan', 'Nilai_Ekspor_Juta_USD', 'Total_Tahunan']].values
y3 = dataset3['Kategori_Ekspor'].values

print("\n--- MATRIX X SEBELUM PREPROCESSING (10 baris pertama) ---")
print(X3[:10])
print("\n--- VECTOR y SEBELUM PREPROCESSING (20 nilai pertama) ---")
print(y3[:20])

# 4. HANDLING MISSING VALUES
print("\n" + "="*70)
print("STEP 1: HANDLING MISSING VALUES")
print("="*70)

# Impute kolom numerik (Nilai_Ekspor dan Total_Tahunan)
imputer3_numeric = SimpleImputer(missing_values=np.nan, strategy='mean')
X3[:, 2:4] = imputer3_numeric.fit_transform(X3[:, 2:4])

print("✓ Missing values pada kolom numerik telah diisi dengan mean")

# Impute kolom kategorikal jika ada di X
imputer3_categorical = SimpleImputer(missing_values=np.nan, strategy='most_frequent')
X3[:, [0, 1]] = imputer3_categorical.fit_transform(X3[:, [0, 1]])

print("✓ Missing values pada kolom kategorikal di X telah diisi dengan modus")

# Handle missing values di y (Kategori_Ekspor)
imputer3_y = SimpleImputer(missing_values=np.nan, strategy='most_frequent')
y3 = imputer3_y.fit_transform(y3.reshape(-1, 1)).ravel()

print("✓ Missing values pada label telah diisi dengan modus")

print("\n--- MATRIX X SETELAH HANDLING MISSING VALUES (10 baris pertama) ---")
print(X3[:10])

# 5. ENCODING DATA KATEGORIKAL (FEATURES)
print("\n" + "="*70)
print("STEP 2: ENCODING DATA KATEGORIKAL - FEATURES")
print("="*70)

# OneHotEncoding untuk Komoditas dan Bulan
ct3 = ColumnTransformer(
    transformers=[
        ('encoder_komoditas', OneHotEncoder(), [0]),
        ('encoder_bulan', OneHotEncoder(), [1])
    ],
    remainder='passthrough'
)

X3 = ct3.fit_transform(X3)
print(f"\n✓ Encoding selesai - Shape setelah encoding: {X3.shape}")
print(f"  - Jumlah komoditas unik: {len(dataset3['Komoditas'].unique())}")
print(f"  - Jumlah bulan unik: {len(dataset3['Bulan'].unique())}")

# 6. ENCODING LABEL (CLASS)
print("\n" + "="*70)
print("STEP 3: ENCODING LABEL")
print("="*70)

le3 = LabelEncoder()
y3 = le3.fit_transform(y3)

print("\n✓ Label encoding selesai")
print(f"Classes: {le3.classes_}")
print(f"Encoded mapping: {dict(zip(le3.classes_, le3.transform(le3.classes_)))}")

print("\n--- VECTOR y SETELAH ENCODING (20 nilai pertama) ---")
print(y3[:20])

# 7. SPLITTING DATASET
print("\n" + "="*70)
print("STEP 4: SPLITTING DATASET")
print("="*70)

X3_train, X3_test, y3_train, y3_test = train_test_split(
    X3, y3, 
    test_size=0.2,
    random_state=42,
    stratify=y3  # Memastikan distribusi kelas seimbang
)

print(f"\n✓ Dataset berhasil dibagi dengan stratified sampling")
print(f"Training set: {X3_train.shape[0]} samples ({X3_train.shape[0]/X3.shape[0]*100:.1f}%)")
print(f"Test set: {X3_test.shape[0]} samples ({X3_test.shape[0]/X3.shape[0]*100:.1f}%)")

print("\nDistribusi kelas di training set:")
unique, counts = np.unique(y3_train, return_counts=True)
for cls, count in zip(unique, counts):
    print(f"  Class {le3.classes_[cls]}: {count} samples ({count/len(y3_train)*100:.1f}%)")

print("\nDistribusi kelas di test set:")
unique, counts = np.unique(y3_test, return_counts=True)
for cls, count in zip(unique, counts):
    print(f"  Class {le3.classes_[cls]}: {count} samples ({count/len(y3_test)*100:.1f}%)")

# 8. FEATURE SCALING
print("\n" + "="*70)
print("STEP 5: FEATURE SCALING")
print("="*70)

# Convert sparse matrix to dense for StandardScaler
X3_train = X3_train.toarray()
X3_test = X3_test.toarray()

# Menggunakan StandardScaler
scaler3 = StandardScaler()
X3_train = scaler3.fit_transform(X3_train)
X3_test = scaler3.transform(X3_test)

print("\n✓ Feature scaling selesai (StandardScaler)")
print("  StandardScaler: mean=0, std=1")

print("\n--- X_train SETELAH SCALING (5 baris pertama) ---")
print(X3_train[:5])

# 9. SUMMARY & INSIGHTS
print("\n" + "="*70)
print("SUMMARY PREPROCESSING SOAL 3")
print("="*70)
print(f"✓ Sumber Data: BPS - Nilai Ekspor Bulanan Hasil Pertanian 2025")
print(f"✓ Total sampel: {dataset3.shape[0]}")
print(f"✓ Jumlah Komoditas: {dataset3['Komoditas'].nunique()}")
print(f"✓ Periode: {dataset3['Bulan'].nunique()} bulan (Januari - Juli)")
print(f"✓ Total fitur awal: {dataset3.shape[1] - 1}")
print(f"✓ Total fitur setelah encoding: {X3_train.shape[1]}")
print(f"✓ Training samples: {X3_train.shape[0]}")
print(f"✓ Test samples: {X3_test.shape[0]}")
print(f"✓ Label classes: {len(le3.classes_)} ({list(le3.classes_)})")
print("\n✓ Preprocessing selesai - Data siap untuk modeling!")

# 10. SAVE PREPROCESSED DATA
np.save('soal3_X_train.npy', X3_train)
np.save('soal3_X_test.npy', X3_test)
np.save('soal3_y_train.npy', y3_train)
np.save('soal3_y_test.npy', y3_test)

# Save scaler dan encoder untuk deployment
import pickle
with open('soal3_scaler.pkl', 'wb') as f:
    pickle.dump(scaler3, f)
with open('soal3_label_encoder.pkl', 'wb') as f:
    pickle.dump(le3, f)

print("\n✓ Data hasil preprocessing soal 3 telah disimpan:")
print("  - ekspor_pertanian_bps_2025.csv")
print("  - soal3_X_train.npy")
print("  - soal3_X_test.npy")
print("  - soal3_y_train.npy")
print("  - soal3_y_test.npy")
print("  - soal3_scaler.pkl")
print("  - soal3_label_encoder.pkl")

# 11. ANALISIS INSIGHTS
print("\n" + "="*70)
print("INSIGHTS DATA EKSPOR PERTANIAN BPS 2025")
print("="*70)

df3_clean = pd.read_csv('ekspor_pertanian_bps_2025.csv')
df3_clean['Nilai_Ekspor_Juta_USD'].fillna(df3_clean['Nilai_Ekspor_Juta_USD'].mean(), inplace=True)

print("\n1. Total Nilai Ekspor per Komoditas (Juta USD):")
total_per_komoditas = df3_clean.groupby('Komoditas')['Nilai_Ekspor_Juta_USD'].sum().sort_values(ascending=False)
for i, (komoditas, nilai) in enumerate(total_per_komoditas.items(), 1):
    print(f"   {i}. {komoditas}: ${nilai:.2f} Juta")

print("\n2. Rata-rata Nilai Ekspor per Bulan (Juta USD):")
avg_per_bulan = df3_clean.groupby('Bulan')['Nilai_Ekspor_Juta_USD'].mean().sort_values(ascending=False)
for bulan, nilai in avg_per_bulan.items():
    print(f"   {bulan}: ${nilai:.2f} Juta")

print("\n3. Distribusi Kategori Ekspor:")
kategori_dist = df3_clean['Kategori_Ekspor'].value_counts()
for kategori, count in kategori_dist.items():
    persen = (count / len(df3_clean)) * 100
    print(f"   {kategori}: {count} komoditas ({persen:.1f}%)")

print("\n4. Komoditas dengan Nilai Ekspor Tertinggi per Bulan:")
print(f"   {df3_clean.loc[df3_clean['Nilai_Ekspor_Juta_USD'].idxmax(), 'Komoditas']}: " + 
      f"${df3_clean['Nilai_Ekspor_Juta_USD'].max():.2f} Juta")

print("\n5. Komoditas dengan Nilai Ekspor Terendah per Bulan:")
print(f"   {df3_clean.loc[df3_clean['Nilai_Ekspor_Juta_USD'].idxmin(), 'Komoditas']}: " + 
      f"${df3_clean['Nilai_Ekspor_Juta_USD'].min():.2f} Juta")

print("\n" + "="*70)
print("SELESAI - KETIGA SOAL BERHASIL DIPROSES!")
print("="*70)
print("\n📊 File yang dihasilkan:")
print("   Soal 1: student_data.csv + model files")
print("   Soal 2: customer_purchase.csv + soal2_*.npy")
print("   Soal 3: ekspor_pertanian_bps_2025.csv + soal3_*.npy + *.pkl")
print("\n✅ Semua data siap untuk tahap Data Mining selanjutnya!")
print("="*70)