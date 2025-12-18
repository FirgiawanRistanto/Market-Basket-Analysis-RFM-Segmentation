# Analisis Big Data: Apriori dan RFM pada Dataset Online Retail

Proyek ini adalah implementasi analisis Big Data untuk segmentasi pelanggan dan penemuan _association rules_ pada dataset "Online Retail". Dua metode utama yang digunakan adalah **RFM (Recency, Frequency, Monetary)** untuk segmentasi pelanggan dan **Apriori** untuk analisis keranjang belanja (_market basket analysis_).

## Fitur Utama

- **Analisis RFM**:
  - Menghitung nilai **Recency, Frequency, dan Monetary** untuk setiap pelanggan.
  - Melakukan _scoring_ dan segmentasi pelanggan ke dalam beberapa kategori seperti "VIP", "Loyal Customer", dan "At Risk".
  - **Opsional**: Clustering pelanggan menggunakan **KMeans** untuk segmentasi yang lebih _data-driven_.

- **Analisis Apriori**:
  - Menemukan _frequent itemsets_ (kombinasi produk yang sering dibeli bersamaan).
  - Menghasilkan _association rules_ untuk mengungkap hubungan antar produk (contoh: "jika pelanggan membeli produk A, maka mereka cenderung membeli produk B").
  - Metrik yang dihitung meliputi **Support, Confidence, dan Lift**.

- **Visualisasi**:
  - Grafik distribusi untuk RFM (Recency, Frequency, Monetary).
  - Bar plot untuk persebaran jumlah pelanggan di setiap segmen RFM.
  - Scatter plot untuk melihat hubungan antar metrik RFM.
  - Visualisasi _itemsets_ dan _rules_ dari Apriori.

## Struktur Proyek

```
proyek-bigdata/
│
├── data/
│   └── online_retail.xlsx      # Dataset utama
│
├── analysis/
│   ├── rfm_analysis.py         # Logika dan pipeline untuk analisis RFM
│   ├── apriori_analysis.py     # Logika dan pipeline untuk Apriori
│   └── utils.py                # (Kosong) Fungsi bantuan jika diperlukan
│
├── main.py                     # Script utama untuk menjalankan semua analisis
├── visualization.py            # Kumpulan fungsi untuk membuat plot/grafik
└── requirements.txt            # Daftar library Python yang dibutuhkan
```

## Instalasi

1. **Clone Repository**
   ```bash
   git clone <URL_REPOSITORY_ANDA>
   cd proyek-bigdata
   ```

2. **Buat dan Aktifkan Virtual Environment**
   - **Windows**:
     ```bash
     python -m venv venv
     .\venv\Scripts\activate
     ```
   - **macOS/Linux**:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install Dependencies**
   Pastikan _virtual environment_ sudah aktif, lalu jalankan:
   ```bash
   pip install -r requirements.txt
   ```

## Cara Menjalankan

Untuk menjalankan keseluruhan proses analisis (RFM dan Apriori) serta menampilkan semua visualisasi, cukup jalankan `main.py`.

```bash
python main.py
```

Output analisis akan ditampilkan di konsol, dan plot visualisasi akan muncul dalam jendela terpisah.

### Konfigurasi (Opsional)

Di dalam `main.py`, Anda dapat:
- Mengaktifkan/menonaktifkan **KMeans clustering** dengan mengubah komentar pada bagian terkait.
- Mengubah parameter untuk Apriori dan RFM jika diperlukan.
