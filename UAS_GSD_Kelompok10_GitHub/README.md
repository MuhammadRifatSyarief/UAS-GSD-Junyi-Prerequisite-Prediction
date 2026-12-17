# Prediksi hubungan prasyarat antarmateri pada graf Junyi

Graf Sains Data · S1 Sains Data UNESA · Kelompok 10 · 2023-C

Studi ini membandingkan MLP tanpa graf (B2) dengan Directed GraphSAGE (G2) untuk memulihkan busur prasyarat yang disembunyikan pada graf berarah berisi 835 materi dan 979 busur. A → B berarti A merupakan prasyarat B.

## Hasil Laporan Kemajuan

Perbandingan arsitektur menggunakan fitur dan loss identik. Setiap model menerima embedding nama SBERT beku dan area berbasis aturan kata kunci, dengan BCE serta listwise. Tidak ada fitur Wikipedia pada kontrol ini.

| Model | AP validasi | AP uji | ROC-AUC uji | Akurasi arah uji |
|---|---:|---:|---:|---:|
| B2 | 0,8700 | 0,8528 ± 0,0298 | 0,9486 | 0,6446 |
| G2 | 0,8940 | 0,8867 ± 0,0432 | 0,9651 | 0,6701 |

Selisih AP kontrol belum signifikan pada uji-t berpasangan eksploratif (p = 0,121). Enam seed memakai satu graf. Dalam analisis tambahan yang merata-ratakan sembilan kondisi per seed, G2 lebih konsisten pada arah, tetapi pada kontrol saja p = 0,299 untuk arah.

**Ablasi Wikipedia.** Sembilan kondisi termasuk kontrol, dua model dan enam seed menghasilkan 108 pelatihan. Seleksi memakai AP validasi dan syarat stabilitas sebelum evaluasi uji. B2 terpilih dengan Wikipedia PCA32 (AP validasi 0,8824 dan uji 0,8513). G2 terpilih tanpa Wikipedia. Belum ada bukti peningkatan AP yang konsisten dari isi artikel pada cakupan 328 materi dan 165 ringkasan unik. Angka B2 pada tabel adalah kontrol untuk membandingkan arsitektur, terpisah dari pemenang seleksi fitur.

![Perbandingan validasi dan uji](figures/Gambar_Ablasi.png)

## Reproduksi di Colab CPU

1. Buka [notebook](notebooks/Ablasi_Wikipedia_Junyi_CPU.ipynb) melalui Colab dan jalankan semua sel. Pilih runtime CPU.
2. Saat diminta pilih kedua berkas di data/raw, yaitu edges.csv dan nodes_wiki.csv. Notebook memverifikasi checksum. Gunakan file asli tanpa ekspor ulang dari Excel.
3. Simpan ZIP keluaran. Aktifkan SIMPAN_DRIVE sebelum mulai bila ingin menyimpan checkpoint lintas sesi.

Eksperimen yang dilaporkan dijalankan pada CPU Linux lokal. Versi paket dan konfigurasi ada di manifest.json dalam ZIP hasil. Perbedaan lingkungan dapat memengaruhi pelatihan. Untuk memeriksa arsip dari direktori utama setelah memasang dependensi, jalankan

```bash
python -m pip install -r requirements.txt
python scripts/check_data.py
python scripts/bandingkan.py
python scripts/Verifikasi_Ablasi_Junyi.py results/Output_Ablasi_Wikipedia_47c3726a97.zip
```

## Validitas dan sumber

Split positif 783/98/98, rasio 1:5 dan seed 0–5. Pengambilan negatif untuk kedua loss mengecualikan pasangan evaluasi dalam dua arah. Pool dibentuk dari keterjangkauan graf lengkap sehingga evaluasi bersifat transduktif. Kandidat negatif jarang memiliki area sama. Heuristik area saja mencapai rerata AP 0,5939. Hasil ini tidak memastikan kebenaran pedagogis hubungan baru. Koreksi sampler dan perubahan lingkungan terjadi bersamaan sehingga pengaruh masing-masing belum diisolasi.

Folder results memuat tabel ringkas dan ZIP lengkap termasuk prediksi, kurva, keputusan validasi dan audit. Bobot model tidak disertakan. Folder figures berisi gambar graf dan hasil eksperimen. Data mentah berasal dari [KCs4EDU](https://huggingface.co/datasets/RalfWang/KCs4EDU), subset Junyi-Prerequisites. ID gabungan dipecah, self-loop dan duplikat dihapus. Kolom area merupakan hasil aturan pada nama materi.

Kode kelompok menggunakan lisensi MIT. Data dan artikel mengikuti ketentuan sumber masing-masing. Penggunaan Junyi untuk keperluan akademik nonkomersial. Rujukan Junyi adalah Chang, Hsu & Chen (2015), Modeling Exercise Relationships in E-Learning: A Unified Approach. Ringkasan artikel berasal dari kontributor [Wikipedia bahasa Inggris](https://en.wikipedia.org/), berdasarkan wiki_title pada data mentah, CC BY-SA 4.0.
