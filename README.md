# Arkavidia 11.0 — AI Engineer Milestone 1: AI-Powered Audience Fit

Repository ini berisi pengembangan pipeline machine learning untuk studi kasus **Telkom AI Connect** pada **Academya Arkavidia 11.0 (Path Project AI Engineer — Milestone 1)**.

## Tujuan Proyek
Membangun sistem pemeringkatan dan prediksi kesesuaian calon undangan (*audience fit*) berdasarkan karakteristik event (`Format`, `Source ToR`, jadwal) serta riwayat registrasi peserta historis di Luma untuk membantu tim Telkom AI Connect menentukan prioritas undangan saat kuota terbatas.

## Cakupan Deliverable Milestone 1
- Notebook pengembangan model (EDA, data cleaning, proxy label, feature engineering anti-leakage, time-based validation, baseline & model pembanding, evaluasi `Precision@K` / `Recall@K`, *error analysis*, dan iterasi perbaikan).
- Trained model & konfigurasi preprocessing untuk scoring event baru.
- Laporan evaluasi dan deck dokumentasi Milestone 1.

## Perbandingan Versi Pipeline (`v1` vs `v2`)

Repo ini menyimpan dua versi pipeline berdampingan agar perbandingan eksperimen tetap transparan dan *reproducible*:

### `v1` — Behavioral & Rule-Based Baseline ([milestone1_audience_fit.ipynb](milestone1_audience_fit.ipynb))
- **File terkait:** `milestone1_audience_fit.ipynb`, `models/audience_fit_model.pkl`, `PIPELINE.md`
- **Apa yang dilakukan:**
  - **Baseline:** Rule-based sederhana berbasis frekuensi historis (`hist_event_count`, *tie-breaker* `recency_days`).
  - **Model & Iterasi:** `LogisticRegression` (9 fitur perilaku inti), tambah `TF-IDF` judul event (10 fitur), pembanding non-linear `HistGradientBoosting`, hingga iterasi final **`LogReg (4 Fitur Stabil)`** (`hist_event_count`, `log_recency_days`, `hist_same_format_ratio`, `hist_same_tor_ratio`) untuk meredam *temporal regime shift* akibat jeda Q1 → Q3 (~5,5 bulan).
  - **Split:** Kronologis per event — Train `Q4E03–Q1E08` (12 event), Val `Q3E01–Q3E02` (2 event), Test `Q3E03–Q3E06` (4 event).
  - **Hasil Test (`Q3E03–Q3E06`):** `P@10 = 0.5000`, `P@20 = 0.3625`, `P@45 = 0.3167`, `R@45 = 0.3869`, `PR-AUC = 0.3293`.

### `v2` — Sentence-BERT Encoder + Decision Models + Split per ToR ([milestone1_audience_fit_v2.ipynb](milestone1_audience_fit_v2.ipynb))
- **File terkait:** `milestone1_audience_fit_v2.ipynb`, `models/audience_fit_model_v2.pkl`, `PIPELINE_v2.md`
- **Apa yang dilakukan:**
  - **Baseline Encoder (Content-Based):** Meng-embed setiap judul event menggunakan **Sentence-BERT (`sentence-transformers/all-MiniLM-L6-v2`)**, membentuk profil tiap peserta dari **rata-rata embedding event yang pernah ia ikuti sebelum cutoff**, meng-embed judul event target, lalu meranking dengan **cosine similarity** (`bert_cos_sim`).
  - **Fine-Tune Decision Models:** Melatih `DecisionTree`, `RandomForest`, `HistGradientBoosting`, dan `LogisticRegression` di atas `bert_cos_sim` + fitur perilaku historis + **3 flag biner "pernah daftar"** (`flag_pernah_daftar_tor_sama`, `flag_pernah_daftar_format_sama`, `flag_repeat_guest`).
  - **Split per ToR:** Train = ToR 1 (`Q4E03–Q4E06`) + ToR 2 awal (`Q1E01–Q1E05`), Val = ToR 2 akhir (`Q1E06–Q1E08`), **Test (Holdout Penuh) = seluruh ToR 3 / Q3 (`Q3E01–Q3E06`, 6 event)**, plus *Expanding Window* murni per-ToR (`ToR 1 → ToR 2` dan `ToR 1+2 → ToR 3`).
  - **Audit Flag "Pernah Daftar" di Q3:** Memverifikasi secara kuantitatif rasio pendaftar berulang vs *cold-start* dan konversi tiap flag pada seluruh event Q3.
  - **Hasil Test Penuh ToR 3 (`Q3E01–Q3E06`, model terpilih `BERT + LogReg Decision`):** `P@10 = 0.5500`, `P@20 = 0.4333`, `P@45 = 0.3519`, `R@45 = 0.4207`, `PR-AUC = 0.3610` *(Baseline BERT murni: `P@45 = 0.1889`, `PR-AUC = 0.2154`)*.

### Ringkasan Perbedaan Utama
| Aspek | `v1` | `v2` |
|---|---|---|
| **Baseline** | Rule-based (`hist_event_count`) | Sentence-BERT (`all-MiniLM-L6-v2`) mean-embedding + cosine similarity |
| **Pemodelan Lanjutan** | `LogReg` & `HistGB` pada fitur perilaku + TF-IDF | Fine-tune Decision Models (`DT`, `RF`, `HistGB`, `LogReg`) di atas BERT CosSim + perilaku + flag |
| **Skema Split** | Kronologis per event (Test: 4 event akhir Q3) | Kronologis per ToR (Test: **seluruh 6 event ToR 3 / Q3**) |
| **Flag "Pernah Daftar"** | Diwakili rasio/jumlah riwayat | Eksplisit 3 flag biner `< cutoff` + tabel audit khusus Q3 |
| **Dependency Tambahan** | Hanya `scikit-learn` (ringan, tanpa PyTorch) | Butuh `sentence-transformers` (`!pip install -q sentence-transformers` di Colab) |

> **Catatan:** Dataset *Participants of Telkom AI Connect Events (Synthesized)* bersifat **sintetis** (20 event, 858 registrasi, 253 *unique guests*). Registrasi ≠ kehadiran, tidak mendaftar ≠ tidak tertarik, dan peserta baru (*cold-start*) berada di luar cakupan pool historis.
