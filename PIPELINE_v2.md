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

### Fitur Inti (Encoder + Perilaku + Flag "Pernah Daftar")
| Fitur | Sumber & Definisi | Tujuan |
|---|---|---|
| `bert_cos_sim` | **Baseline Encoder BERT (`sentence-transformers/all-MiniLM-L6-v2`):** embed tiap `Event Name` menjadi vektor 384-dim, profil peserta = **rata-rata embedding** event historis (`< T_cutoff`), lalu **cosine similarity** ke embedding judul event target | Kecocokan semantik judul event (juga dipakai langsung sebagai skor Baseline) |
| `hist_event_count` | Jumlah event unik sebelum cutoff | Loyalitas / frekuensi umum |
| `log_recency_days` | `log1p((T_cutoff - max(Tanggal Daftar)).days)` | Kedekatan waktu interaksi terakhir (tahan *gap* Q1→Q3) |
| `hist_same_format_ratio` | `hist_same_format_count / hist_event_count` | Proporsi kecenderungan ke `Format` target |
| `hist_same_tor_ratio` | `hist_same_tor_count / hist_event_count` | Proporsi keterlibatan pada ToR target |
| `flag_pernah_daftar_tor_sama` | `1` jika pernah daftar di `Source ToR` sama `< T_cutoff`, else `0` | **Flag "pernah daftar"** pada rangkaian/ToR yang sama (dicek di Q3) |
| `flag_pernah_daftar_format_sama` | `1` jika pernah daftar di `Format` sama `< T_cutoff`, else `0` | Flag pernah daftar di format serupa |
| `flag_repeat_guest` | `1` jika `hist_event_count >= 2` `< T_cutoff`, else `0` | Flag peserta berulang (*repeat guest*) |

### Fitur yang Dilarang / Di-drop
- `target_is_same_city` — **di-drop**, karena `01_Event_Master` tidak memiliki kolom lokasi per event.
- `Kontak Peserta`, `Nama Peserta` — pengenal mentah (hanya kunci *join* & pelaporan).
- `Approval Status` — konstan (`approved`).
- `Participant Count`, `Repeat Guests in Event` — baru diketahui setelah event selesai (*leakage*).
- String mentah `Source ToR` sebagai *one-hot* — di-drop karena ToR 3 (`Q3 2026`) belum pernah muncul di Train.

---

## Tahap 5 — Chronological Split per ToR (Wajib Urut Waktu Sesuai BAB 4.5.1)
Split dikunci kronologis di batas **ToR** (seluruh kandidat 1 event berada di partisi yang sama, dan **ToR 3 / Q3 sepenuhnya di-holdout sebagai Test**):
- **Riwayat awal (tanpa kandidat historis, `n_pool = 0`):** `Q4E01` & `Q4E02` (awal ToR 1).
- **Train:** **ToR 1** (`Q4E03–Q4E06`) + **ToR 2 awal** (`Q1E01–Q1E05`) — **9 event** (936 baris, 184 positif).
- **Validation:** **ToR 2 akhir** (`Q1E06–Q1E08`) — **3 event** (591 baris, 104 positif) untuk seleksi model tanpa menyentuh ToR 3.
- **Test (Holdout Penuh ToR 3 / Q3):** **Seluruh ToR 3** (`Q3E01–Q3E06`) — **6 event** (1.419 baris, 226 positif), sekaligus menjadi lokasi audit **Flag "pernah daftar" dicek dari Q3**.
- *Aturan preprocessing:* `TfidfVectorizer` (`title_encoder`), `SimpleImputer`, dan `StandardScaler` wajib di-**fit hanya pada Train**.

### Evaluasi Diagnostik Tambahan — Expanding Window Murni per-ToR
Dijalankan **terpisah dari evaluasi utama & `.pkl`**, dengan *fresh fit* encoder + model di tiap fold tanpa pernah membelah satu ToR pun:
- **Fold 1 (ToR 1 → ToR 2):** Train `Q4E03–Q4E06` → Test `Q1E01–Q1E08`
- **Fold 2 (ToR 1 + ToR 2 → ToR 3):** Train `Q4E03–Q1E08` → Test `Q3E01–Q3E06`

---

## Tahap 6 — Baseline Encoder & Fine-Tune Decision Models
Semua model dievaluasi pada **event, kandidat, dan cutoff yang identik**:
1. **Baseline (BERT Encoder Mean-Embedding Cosine Similarity):** Peringkat murni dari `bert_cos_sim` (`sentence-transformers/all-MiniLM-L6-v2`, rata-rata embedding judul event historis per orang vs embedding judul event target). *(Sebagai referensi tambahan, ditampilkan pula `TF-IDF Mean-Emb CosSim` dan `Rule-Based hist_event_count`.)*
2. **Fine-Tune 1 (`BERT + DecisionTree`, `max_depth=3`):** Model pohon keputusan pada `bert_cos_sim` + fitur perilaku + flag "pernah daftar".
3. **Fine-Tune 2 (`BERT + RandomForest`, `max_depth=3`):** Ensemble pohon keputusan pada fitur yang sama.
4. **Fine-Tune 3 (`BERT + HistGB`, `max_depth=2`):** Boosted decision trees pada fitur yang sama.
5. **Fine-Tune 4 (`BERT + LogReg Decision`):** Decision model linear terstandarisasi pada fitur yang sama (terpilih otomatis berdasarkan `P@45 -> PR-AUC` pada Validation).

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
