# Optimasi Bobot AHP Menggunakan Algoritma Genetika (AHP–GA)

**Pemilihan Platform Iklan Digital Berdasarkan Kinerja Kampanye (`Google Ads`, `Meta Ads`, `TikTok Ads`)**  
Proyek Ujian Akhir Semester (UAS) — Mata Kuliah **Teknik Optimasi**  
Program Studi S1 Sains Data, FMIPA, Universitas Negeri Surabaya (UNESA)

> **Catatan Data**: Eksperimen ini menggunakan dataset sintetis (*Global Ads Performance*, lisensi CC0). Seluruh hasil mencerminkan evaluasi komputasional pada dataset ini dan bukan klaim keunggulan platform di dunia nyata.

---

## Ringkasan Proyek

Pemilihan bobot kriteria dalam *Analytic Hierarchy Process* (AHP) secara manual rentan terhadap subjektivitas. Proyek ini mengadaptasi pendekatan **AHP–GA** dari Pradini dkk. (2024) ke data kampanye iklan digital kuantitatif berdimensi waktu, dengan perbaikan metodologis berupa:

- **Implementasi *from scratch*** untuk perhitungan AHP, korelasi peringkat Spearman, Algoritma Genetika (GA), dan pembanding *Random Search* (tanpa pustaka optimasi *black-box*).
- **Penegakan kendala konsistensi AHP** ($\text{CR} \le 0{,}10$) secara eksplisit melalui fungsi penalti saat evolusi.
- **Evaluasi kronologis (*out-of-time*)**: indikator bulan berjalan ($t$) membentuk peringkat rekomendasi untuk bulan berikutnya ($t+1$) dan diuji terhadap peringkat **ROAS aktual** bulan $t+1$ (Train 6 pasang, Validasi 2 pasang, Test 3 pasang).
- **Halaman *Data Storytelling* Interaktif Streamlit (`app.py`)** untuk demonstrasi langsung saat presentasi akhir: alur narasi visual 5 babak (profil data, konflik bobot awal, optimasi GA & konvergensi, Front Pareto *Korelasi vs. CR*, pembuktian periode test, dan simulasi sensitivitas bobot secara *real-time*).

---

## Alur Kerja Algoritma

```mermaid
flowchart LR
    A["Dataset Kampanye<br/>(1.800 baris, 2024)"] --> B["Agregasi Bulanan<br/>CTR, CPC, CVR, ROAS"]
    B --> C["Prioritas Lokal<br/>(1/CPC & Normalisasi)<br/>+ Split Kronologis"]
    C --> D["Evolusi GA (60 Generasi)<br/>Kromosom 3 Gen Skala Saaty"]
    D --> E{"Cek Konsistensi<br/>CR ≤ 0,10?"}
    E -- "Tidak" --> F["Penalti Fitness<br/>−2 − CR"]
    E -- "Ya" --> G["Fitness = Rata-rata<br/>Spearman Train"]
    F --> D
    G --> D
    D --> H["Seleksi Validasi<br/>& Uji Test (Okt–Des)<br/>+ Sensitivitas ±10%"]
```

---

## Formulasi Matematis

1. **Variabel Keputusan** (kromosom 3 gen dari 17 nilai skala Saaty):
   $$x = (a, b, c) \in \left\{\tfrac{1}{9}, \tfrac{1}{8}, \dots, 1, \dots, 8, 9\right\}^3, \quad A(x) = \begin{bmatrix} 1 & a & b \\ 1/a & 1 & c \\ 1/b & 1/c & 1 \end{bmatrix}$$
   dengan $a$ = perbandingan `CTR:CPC`, $b$ = `CTR:CVR`, dan $c$ = `CPC:CVR`.

2. **Bobot Kriteria & Konsistensi AHP**:
   $$w_i = \frac{1}{3}\sum_{j=1}^{3}\frac{A_{ij}}{\sum_{k=1}^{3} A_{kj}}, \quad \lambda_{\max} \approx \frac{1}{3}\sum_{i=1}^{3}\frac{(Aw)_i}{w_i}, \quad \text{CI} = \frac{\lambda_{\max}-3}{2}, \quad \text{CR} = \frac{\text{CI}}{0{,}58}$$

3. **Prioritas Lokal & Skor Platform**:
   - `CTR` dan `CVR` bersifat *benefit* ($u_{pj} = x_{pj}$), sedangkan `CPC` bersifat *cost* ($u_{pj} = 1/x_{pj}$).
   - Normalisasi kolom menghasilkan prioritas lokal $v_{pj,t} = u_{pj,t} / \sum_p u_{pj,t}$.
   - Skor platform bulan $t$: $S_{p,t} = \sum_{j=1}^{3} w_j v_{pj,t}$.

4. **Fungsi Objektif & Kendala**:
   $$\max_{x} \; F(x) = \frac{1}{|T_{\text{train}}|} \sum_{t \in T_{\text{train}}} \rho\left(S_t, \text{ROAS}_{t+1}\right) \quad \text{subject to } \text{CR}(x) \le 0{,}10$$
   Kandidat yang melanggar $\text{CR} > 0{,}10$ diberi fitness penalti $-2 - \text{CR}(x)$ sehingga selalu kalah dari kandidat layak yang bernilai pada $[-1, 1]$.

---

## Ringkasan Hasil Eksperimen

### 1. Bobot Kriteria Optimal
Konfigurasi terpilih berdasarkan validasi (dengan *tie-breaker* populasi, mutasi, dan seed terkecil): `populasi = 20`, `mutasi = 0,10`, `generasi = 60`, `seed = 11`, menghasilkan gen **`[1/2, 2, 8]`** dengan **`CR = 0,0466`** ($\le 0{,}10$).

| Kriteria | Bobot Setara | AHP Awal | AHP–GA |
| :--- | :---: | :---: | :---: |
| **CTR** | 0,3333 | 0,2973 | **0,2584** |
| **CPC** | 0,3333 | 0,1638 | **0,6380** |
| **CVR** | 0,3333 | 0,5390 | **0,1036** |

### 2. Perbandingan Model (Rata-rata Korelasi Spearman)

| Model | Train (Jan–Jun) | Validasi (Jul–Agu) | Test (Sep–Nov → Okt–Des) |
| :--- | :---: | :---: | :---: |
| Bobot setara | 0,8333 | 0,7500 | 0,8333 |
| AHP awal | 0,5000 | 0,5000 | 0,5000 |
| Random search (1.220 evaluasi) | 1,0000 | 1,0000 | 1,0000 |
| **AHP–GA** | **1,0000** | **1,0000** | **1,0000** |

### 3. Rekomendasi Periode Test (Okt–Des 2024)
Pada seluruh bulan uji (`2024-10`, `2024-11`, `2024-12`), urutan rekomendasi AHP–GA (**#1 TikTok Ads → #2 Meta Ads → #3 Google Ads**) cocok sepenuhnya dengan urutan ROAS aktual, dan uji sensitivitas gangguan bobot **±10%** mempertahankan korelasi test sebesar **`1,0000`**.

![Grafik Konvergensi GA](hasil/konvergensi.png)

### Catatan & Keterbatasan
- Ruang pencarian 3 gen hanya memiliki $17^3 = 4.913$ kombinasi sehingga *Random Search* juga mencapai `1,0000`. Eksperimen ini menunjukkan pencarian bobot secara komputasional meningkatkan performa dibanding AHP awal (`+0,5000`), tetapi belum membuktikan mekanisme evolusi GA lebih unggul daripada pencarian acak pada dimensi 3 gen.
- Dataset bersifat sintetis, hanya memuat 3 alternatif dan 11 pasangan bulan, serta agregasi bulanan menggabungkan negara, industri, dan tipe kampanye.

---

## Struktur Repositori

```text
├── app.py                                # Dasbor interaktif Streamlit (nilai tambah presentasi)
├── solver_ahp_ga.py                      # Modul solver AHP, GA, Random Search, Pareto & sensitivitas
├── Optimasi_Bobot_AHP_GA.ipynb           # Notebook utama eksperimen (14 bagian, reproducible)
├── requirements.txt                      # Daftar dependensi Python
├── PANDUAN.txt                           # Panduan singkat eksekusi notebook
├── data/
│   └── global_ads_performance_dataset.csv
├── hasil/                                # Output tabel CSV dan grafik konvergensi dari notebook
│   ├── bobot_kriteria.csv
│   ├── eksperimen_ga.csv
│   ├── evaluasi_model.csv
│   ├── konvergensi.png
│   ├── random_search.csv
│   ├── rekomendasi_test.csv
│   ├── ringkasan_parameter.csv
│   └── sensitivitas_bobot.csv
├── ilustrasi_rumus/                      # Gambar persamaan matematis untuk notebook
└── CE+8011.pdf                           # Salinan lokal artikel acuan (Pradini dkk., 2024)
```

---

## Cara Instalasi & Menjalankan

### 1. Instalasi Dependensi
Pastikan Python 3.10+ sudah terpasang, lalu jalankan dari folder root repositori:

```bash
python -m pip install -r requirements.txt
```

### 2. Menjalankan Halaman Interaktif Streamlit
```bash
streamlit run app.py
```
Aplikasi disusun dalam format **cerita visual satu halaman** (5 babak + lampiran teknis terlipat):
1. **01 · Mengenal Data** — *small multiples* 4 indikator (`CTR`, `CPC`, `CVR`, `ROAS`) dan tren bulanan 2024.
2. **02 · Konflik** — *slope chart* yang menunjukkan bagaimana asumsi AHP awal menukar posisi Google Ads dan Meta Ads.
3. **03 · Titik Balik** — *dumbbell chart* pergeseran bobot, kontrol parameter GA *inline*, lintasan konvergensi, dan Front Pareto (*Korelasi vs. CR*).
4. **04 · Pembuktian pada Periode Baru** — hasil evaluasi Test (Okt–Des 2024) dan perbandingan kritis terhadap *Random Search*.
5. **05 · Coba Sendiri** — simulasi geser bobot *real-time* dan kurva ketahanan `−50%` s.d. `+50%`, diikuti 3 lampiran teknis (trace bulanan, benchmark 4 konfigurasi × 5 seed, dan formulasi LaTeX).

### 3. Menjalankan Notebook Reproducible
Buka `Optimasi_Bobot_AHP_GA.ipynb` melalui Jupyter atau VS Code, pilih kernel Python yang sama, lalu jalankan seluruh sel secara berurutan (Bagian 1 sampai 14).

---

## Referensi

- Pradini, R. S., Anshori, M., & Haris, M. S. (2024). *Optimasi Weight AHP Menggunakan Genetic Algorithm untuk Rekomendasi Platform Media Sosial sebagai Sarana Promosi Digital*. Jurnal Teknologi Informasi dan Ilmu Komputer (JTIIK), 11(5), 1077–1084. https://doi.org/10.25126/jtiik2024118011
- Nudrat Abbas. *Global Ads Performance (Google, Meta, TikTok)*, versi 1, CC0. https://www.kaggle.com/datasets/nudratabbas/global-ads-performance-google-meta-tiktok
- Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice* (3rd ed.), Chapter 5. OTexts.
- Tashman, L. J. (2000). *Out-of-sample tests of forecasting accuracy: An analysis and review*. International Journal of Forecasting, 16(4), 437–450.
