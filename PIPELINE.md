# Pipeline Milestone 1 — Telkom AI Connect: Audience Fit

Dokumen ini adalah acuan kerja final agar pengerjaan notebook, model, laporan, dan deck tetap fokus dan tidak keluar dari ruang lingkup **Milestone 1 (Academya Arkavidia 11.0)**.

- **Dataset:** *Participants of Telkom AI Connect Events (Synthesized)* — bersifat **sintetis** (20 event, 858 baris registrasi, 253 *unique guests*).
- **Sumber Data (URL Export):** `https://docs.google.com/spreadsheets/d/1HFTEigJItI8saZhH7bb0xKzsAsOSUyrLUcr0tJ5Oi88/export?format=xlsx` (belum disimpan lokal; dimuat langsung seperti di Colab awal).
- **Pendekatan Kode:** Ringkas, flat, vectorized (`pandas`, `numpy`, `scikit-learn`, `joblib`), tanpa deep learning / PyTorch / API deployment.
- **Tenggat Pengumpulan:** Jumat, 18 Desember 2026, pukul 23.59 WIB.

```mermaid
flowchart LR
    A["1. Load & Clean"] --> B["2. EDA & Tanggal"]
    B --> C["3. Cutoff, Pool & Label"]
    C --> D["4. Feature Engineering"]
    D --> E["5. Time/ToR Split"]
    E --> F["6. Baseline & Model + Iterasi"]
    F --> G["7. Evaluasi & Error Analysis"]
    G --> H["8. Export .pkl & Inference"]
```

---

## Tahap 1 — Data Loading & Cleaning
**Tujuan:** Menyatukan `01_Event_Master` dan 20 tab registrasi ke format tabel bersih yang siap diolah.
- Muat `01_Event_Master` (buang kolom `Unnamed: 8`, `Synthetic Dataset Summary`, `Unnamed: 10`).
- Muat seluruh 20 tab event (`header=4`), buang kolom `Unnamed:*` dan baris kosong, ekstrak `kode_event` dari nama tab dengan mengambil bagian **sebelum `_`** (`tab.split("_")[0]`, bagian `_` dan setelahnya diabaikan) agar identik dengan `Event ID` di `01_Event_Master`.
- Normalisasi format tanggal (termasuk bulan Indonesia seperti `Agu` → `Aug`) untuk `Event Date` dan `Tanggal Daftar`.
- Pemeriksaan kualitas wajib:
  - Kesesuaian `kode_event` antar-tab dengan `Event ID` di master.
  - Konsistensi pasangan `Nama Peserta` ↔ `Kontak Peserta`.
  - Cek *missing values* per kolom.
  - Terapkan 1 aturan deduplikasi eksplisit untuk duplikat `(Kontak Peserta, kode_event)` (simpan registrasi paling awal) dan laporkan jumlah baris yang terdampak.
- Tandai `Approval Status` (seluruhnya `approved`) untuk dikeluarkan dari pemodelan.

---

## Tahap 2 — EDA Singkat, Visualisasi & Validasi Jadwal
**Tujuan:** Memahami distribusi data sekaligus mengunci keputusan `cutoff`, `K`, dan `split`.
- Jumlah pendaftar & *repeat guests* per event (`35–49` peserta per event; rata-rata `~43` peserta).
- Rentang `Tanggal Daftar` relatif terhadap `Event Date` tiap event (deteksi tumpang tindih pendaftaran).
- Catat event yang berada di tanggal sama (`Q1E01`/`Q1E02` pada `29-Jan-2026`, `Q3E05`/`Q3E06` pada `15-Sep-2026`) atau berjarak 1 hari (`Q4E01`/`Q4E02`).
- Catat jeda antar-kuartal (khususnya **Q1 2026 → Q3 2026 ≈ 5,5 bulan**) untuk menafsirkan fitur aktivitas 1Q (`hist_event_last_90d`).
- Cek sebaran `Lokasi Domain Peserta` (dipakai hanya untuk EDA & *error analysis*, **bukan** fitur atau alasan rekomendasi).
- **Visualisasi wajib (`matplotlib`):**
  - Bar chart jumlah pendaftar & *repeat guests* per event (urut kronologis).
  - Timeline rentang `Tanggal Daftar` vs `Event Date` tiap event (menunjukkan overlap & jeda Q1 → Q3).
  - Histogram frekuensi partisipasi peserta (`1`, `2`, `3+` event) dan bar chart distribusi `Format`.
  - Bar chart sebaran top kota `Lokasi Domain Peserta`.

---

## Tahap 3 — Cutoff, Candidate Pool & Proxy Label (Anti-Leakage)
**Tujuan:** Membentuk unit observasi `(Kontak Peserta, Event ID)` tanpa kebocoran data masa depan, sekaligus menjaga agar simulasi tetap realistis sebelum registrasi event target dibuka.
- **Aturan Cutoff & Filter Riwayat:** Tetapkan `T_cutoff(E_t) = min(Tanggal Daftar pada E_t)` (tepat sebelum pendaftaran $E_t$ dibuka) dan bangun tabel riwayat bersih dengan **2 filter wajib**:
  ```python
  log_hist = df[(df["Tanggal Daftar"] < t_cutoff) & (df["kode_event"] != event_id)]
  ```
  - Semua baris dengan `Tanggal Daftar >= T_cutoff(E_t)` dibuang (mencegah data masa depan & overlap registrasi event sesudah $E_t$).
  - Semua baris dengan `kode_event == E_t` dibuang (mencegah data event target itu sendiri masuk ke fitur).
- **Candidate Pool:** Seluruh `Kontak Peserta` yang tersisa di `log_hist` (`log_hist["Kontak Peserta"].unique()`, yaitu peserta dengan ≥ 1 registrasi yang lolos 2 filter di atas).
  - Event paling awal (`Q4E01` dan `Q4E02`, keduanya mulai registrasi `2025-09-25`) belum memiliki kandidat historis (`n_pool = 0`), sehingga hanya menjadi pembentuk riwayat.
  - Peserta yang tidak ada di `log_hist` (baru pertama kali muncul di $E_t$) dicatat jumlahnya sebagai *cold-start* di luar cakupan model.
- **Proxy Label:**
  - `y = 1` jika kandidat historis tercatat mendaftar pada $E_t$.
  - `y = 0` jika kandidat historis tidak tercatat mendaftar pada $E_t$.
- **Logging wajib per event:** tanggal `T_cutoff(E_t)`, jumlah kandidat, jumlah positif (`y=1`), jumlah negatif (`y=0`), jumlah *cold-start*.
- **Self-check (`assert`):** pastikan seluruh baris `log_hist` memenuhi `Tanggal Daftar < T_cutoff(E_t)` **dan** `kode_event != E_t`.

---

## Tahap 4 — Feature Engineering (Final yang Disepakati)
Semua fitur dihitung **hanya dari log registrasi `< T_cutoff(E_t)`**.

### Fitur Inti (Iterasi 0)
| Fitur | Sumber & Definisi | Tujuan |
|---|---|---|
| `hist_event_count` | Jumlah event unik sebelum cutoff | Loyalitas / frekuensi umum |
| `recency_days` | `(T_cutoff - max(Tanggal Daftar)).days` | Kedekatan waktu interaksi terakhir |
| `hist_tenure_days` | `(T_cutoff - min(Tanggal Daftar)).days` | Lama peserta dikenal komunitas |
| `hist_event_last_90d` | Jumlah event unik dalam **90 hari (1Q)** sebelum cutoff | Aktivitas terkini (membedakan aktif konsisten vs vakum lalu baru balik) |
| `hist_unique_formats` | Jumlah nilai `Format` unik yang pernah didaftari | Luas minat peserta (dari kolom `Format`, bukan `Source ToR`) |
| `hist_same_format_count` | Jumlah event sebelumnya dengan `Format` sama seperti $E_t$ | Preferensi pada jenis sesi event target |
| `hist_same_format_ratio` | `hist_same_format_count / hist_event_count` | Proporsi kecenderungan ke `Format` target |
| `hist_same_tor_count` | Jumlah event sebelumnya dengan `Source ToR` sama seperti $E_t$ | Keterlibatan pada rangkaian/ToR yang sama |
| `hist_same_tor_ratio` | `hist_same_tor_count / hist_event_count` | Proporsi keterlibatan pada ToR target |

### Fitur Tambahan (Iterasi 1 — Topic Matching Ringan)
| Fitur | Sumber & Definisi | Tujuan |
|---|---|---|
| `hist_title_tfidf_sim` | *Cosine similarity* TF-IDF antara `Event Name` target vs gabungan judul event historis peserta sebelum cutoff (`TfidfVectorizer` di-**fit hanya pada event Train**) | Kemiripan topik walau judul event baru belum pernah muncul (alternatif ringan & explainable dari BERT) |

### Fitur yang Dilarang / Di-drop
- `target_is_same_city` — **di-drop**, karena `01_Event_Master` tidak memiliki kolom lokasi per event.
- `Kontak Peserta`, `Nama Peserta` — pengenal mentah (hanya kunci *join* & pelaporan).
- `Approval Status` — konstan (`approved`).
- `Participant Count`, `Repeat Guests in Event` — baru diketahui setelah event selesai (*leakage*).
- String mentah `Source ToR` sebagai *one-hot* — di-drop karena ToR 3 (`Q3 2026`) belum pernah muncul di Train.

---

## Tahap 5 — Chronological Split (Wajib Urut Waktu Sesuai BAB 4.5.1)
Karena Guideline BAB 4.5.1 mewajibkan event lama untuk Train dan event baru untuk Test (**tidak boleh** mengambil event Test dari ToR lama sementara Train memuat ToR baru), split tetap dikunci kronologis per event (seluruh kandidat 1 event di partisi yang sama):
- **Riwayat awal (tanpa kandidat historis, `n_pool = 0`):** `Q4E01` & `Q4E02` (Nov 2025; keduanya membuka registrasi `2025-09-25`).
- **Train:** `Q4E03`–`Q4E06` (ToR 1, 4 event; catatan `Q4E04` memiliki `y=1 = 0`) + `Q1E01`–`Q1E08` (ToR 2, 8 event) — **12 event efektif**.
- **Validation:** `Q3E01`–`Q3E02` (2 event awal ToR 3) — secara kronologis *setelah* Train dan *sebelum* Test.
- **Test:** `Q3E03`–`Q3E06` (4 event terbaru ToR 3) — **4 event**.
- *Catatan soal `hist_title_tfidf_sim` di ToR 3:* TF-IDF tidak butuh judul yang persis sama, cukup irisan kata penting (`AI`, `business`, `clinic`, `workshop`, `innovation`, `growth`, dll.) — nanti di notebook kita cek *vocabulary overlap* Train vs Test untuk memvalidasinya secara jujur.
- *Aturan preprocessing:* `SimpleImputer`, `StandardScaler`, dan `TfidfVectorizer` wajib di-**fit hanya pada Train** (via `sklearn.pipeline.Pipeline`). Jika memakai *class weighting* / *sampling* saat train, pool **Val/Test tetap utuh**.

### Evaluasi Diagnostik Tambahan — Expanding Window per-ToR
Dijalankan **terpisah dari evaluasi utama** hanya untuk mengecek stabilitas performa lintas ketiga ToR (bukan untuk memilih skema split):
- **Fold ToR 1:** Train `Q4E03–Q4E04` (20 baris: 4 positif, 16 negatif — ukuran sangat kecil, sekadar diagnostik) → Test `Q4E05–Q4E06`
- **Fold ToR 2:** Train `Q4E03–Q1E05` → Test `Q1E06–Q1E08`
- **Fold ToR 3:** Train `Q4E03–Q3E02` → Test `Q3E03–Q3E06`
- **Aturan Anti-Leakage Evaluasi Diagnostik:**
  1. **Pisahkan jalur kode:** Jangan pernah menyentuh / memuat file `.pkl` di dalam blok Evaluasi Diagnostik.
  2. **Fresh instance per fold:** Jangan memakai ulang objek model yang sudah di-fit; ekstrak hanya kamus parameter (`model.get_params()` / `best_params_`), lalu instansiasi pipeline & model baru di dalam loop setiap fold.
  3. **Hyperparameter default (opsional):** Gunakan hyperparameter default untuk menguji stabilitas algoritma tanpa bias *tuning* dari data masa depan.

*(Catatan: jumlah event Train/Val/Test final dapat disesuaikan 1–2 event jika EDA menemukan kasus batas cutoff, namun prinsip kronologis & tidak ada event terbelah tetap dikunci.)*

---

## Tahap 6 — Baseline, Model Pembanding & Iterasi
Semua model dievaluasi pada **event, kandidat, dan cutoff yang identik**:
1. **Baseline (Rule-Based):** Peringkat berdasarkan `hist_event_count` (menurun), *tie-breaker* `recency_days` (menaik), lalu `Kontak Peserta` (menaik, agar deterministik).
2. **Model Pembanding (Iterasi 0):** `Pipeline([SimpleImputer, StandardScaler, LogisticRegression(random_state=42)])` pada **9 Fitur Inti**.
3. **Iterasi 1 (Feature Engineering):** Model `LogisticRegression` yang sama + fitur `hist_title_tfidf_sim` (10 fitur). Bandingkan *before vs after* apa adanya.
4. **Iterasi 2 *(opsional bila perlu pembanding non-linear)*:** `HistGradientBoostingClassifier` atau `RandomForestClassifier` (ringan, bawaan `scikit-learn`) pada fitur & split yang sama.

**Aturan Output Ranking & Alasan Deterministik (Tanpa LLM):**
- Kolom wajib: `Kontak Peserta`, `Event ID`, `score`, `rank`, `alasan_rekomendasi`, `tie_breaker_note`.
- *Tie-breaker* eksplisit: `score` (desc) → `recency_days` (asc) → `Kontak Peserta` (asc).
- **Alasan rank otomatis (bukan LLM, zero halusinasi):**
  - Hitung kontribusi per fitur dari `LogisticRegression` (`coef_i * x_scaled_i`), ambil 2–3 kontributor positif teratas, lalu susun dengan template kalimat berbasis angka riwayat asli (mis. *"8 event historis (terakhir 12 hari lalu), 3x format Workshop (38%), aktif 2 event dalam 90 hari terakhir"* + kata kunci TF-IDF yang cocok bila Iterasi 1 aktif).
  - Untuk kasus skor seri, isi `tie_breaker_note` secara eksplisit (mis. *"Skor seri; unggul recency lebih dekat"* atau *"Recency sama; urut ID `Kontak Peserta`"*).
- Jelaskan bahwa `score` digunakan sebagai **urutan prioritas relatif** (*ranking*), bukan jaminan probabilitas kehadiran.

---

## Tahap 7 — Evaluasi, Explainability & Error Analysis
- **Metrik Ranking:** `Precision@K` dan `Recall@K` (per event + rata-rata) untuk beberapa kuota realistis: `K = 10`, `20`, dan `45` (mengikuti rata-rata jumlah pendaftar per event `~43`).
  - Edge case ditangani eksplisit + `assert`: `jumlah kandidat < K` memakai `min(K, n_kandidat)`; `jumlah positif == 0` ditandai `NaN` dan dikecualikan dari rata-rata.
- **Metrik Pelengkap:** `PR-AUC` (*Average Precision*).
- **Visualisasi Evaluasi (`matplotlib`):** grafik perbandingan `Precision@K` & `Recall@K` antar model, serta *bar chart* koefisien/bobot fitur `LogisticRegression`.
- **Explainability (Human-in-the-Loop):**
  - Ambil 1 event Test (mis. `Q3E06`), tampilkan Top-K beserta `alasan_rekomendasi` berbasis bukti perilaku (frekuensi, recency, kecocokan `Format`, aktivitas 90 hari, kata kunci TF-IDF bila dipakai).
  - Tampilkan bobot/koefisien `LogisticRegression` untuk menunjukkan sinyal mana yang paling memengaruhi skor.
- **Error Analysis:**
  - Contoh **False Positive** (*high-rank* di Top-K tapi `y = 0`).
  - Contoh **False Negative** (*registrant* `y = 1` tapi berada di luar Top-K).
  - Tinjau pola kesalahan menurut `Format`, panjang riwayat (`hist_event_count`), serta cek sebaran kota `Lokasi Domain Peserta` **sebagai diagnostik bias/error saja** (sesuai BAB 4.6.2 — **bukan** fitur maupun alasan rekomendasi).
- **Keterbatasan yang wajib dicantumkan:** dataset sintetis, registrasi ≠ kehadiran, tidak mendaftar ≠ tidak tertarik (bisa kurang info/bentrok jadwal/jangkauan promosi), peserta *cold-start* di luar cakupan model.

---

## Tahap 8 — Export Trained Model & Inference Event Baru
- Simpan pipeline terbaik + daftar fitur + metadata cutoff/split + `TfidfVectorizer` (jika terpilih) ke file `.pkl` menggunakan `joblib.dump`.
- Lakukan uji **`assert` konsistensi reload**: muat kembali `.pkl` dan pastikan skor identik (`np.allclose`) dengan hasil sebelum disimpan.
- Sediakan fungsi reusable `recommend_for_new_event(event_name, event_format, source_tor, event_date, cutoff_date, top_k=45)` yang menerima karakteristik event baru dan mengembalikan tabel Top-K + alasan berbasis riwayat.
- Sertakan skema input & contoh cara memuat ulang model (tanpa API/deployment).

---

## Tahap 9 — Checklist Deliverables Akhir
1. **Notebook (`.ipynb`)** — *Run All* bersih dari awal sampai akhir di Colab/Jupyter.
2. **Trained Model (`.pkl` + config/skema input)** — terverifikasi setelah reload.
3. **Laporan Evaluasi (`.pdf` / `.docx`)** — merujuk angka & tabel persis dari notebook.
4. **Deck Dokumentasi (`AI_M1_[NamaKelompok]_Deck.pdf`)** — 10 bagian sesuai BAB 5.4 + tautan akses peninjau ke 3 deliverable lainnya, diunggah ke website Arkavidia sebelum **18 Des 2026, 23.59 WIB**.
