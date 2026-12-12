# Project Rules — Arkavidia 11.0 Milestone 1 (Telkom AI Connect: Audience Fit)

## 1. Coding Style: Ponytail (`full`)
- **Minimal & Boring:** Pakai fitur bawaan Python + library standar Colab (`pandas`, `numpy`, `scikit-learn`, `joblib`). Dilarang menambah dependency baru jika 1–5 baris stdlib/pandas/sklearn sudah cukup.
- **Flat > Abstract:** Fungsi pendek & langsung pakai; jangan buat class/wrapper/factory/config boilerplate untuk sesuatu yang dipakai sekali.
- **Deletion > Addition:** Hapus kolom/langkah yang tidak dipakai model. Gunakan operasi vectorized `pandas` dan `sklearn.pipeline.Pipeline`.
- **Self-Check Wajib:** Setiap logika non-trivial (cutoff anti-leakage, metrik ranking, load-reload model) wajib punya minimal satu `assert` check yang gagal jika logikanya rusak.
- **Komentar Singkat:** Komentar hanya untuk alasan non-obvious atau `# ponytail: <batasan & upgrade path>`, bukan menjelaskan apa yang sudah jelas dari kode.
- **Ringkas di Output:** Utamakan kode & tabel ringkas; penjelasan maksimal seperlunya untuk kebutuhan laporan/deck.

## 2. MVP Scope (Milestone 1 — Tenggat: 18 Des 2026)
Deliverables minimum yang harus berjalan end-to-end dan reproducible (`Run All` di Colab):
1. **Data Loading & Cleaning:** Parse `01_Event_Master` + 20 tab event, normalisasi tanggal (termasuk bulan `Agu` -> `Aug`), buang kolom `Unnamed:*` dan baris kosong, cek duplikat `(Kontak Peserta, kode_event)` & konsistensi ID.
2. **Candidate Pool & Proxy Label:** Unit observasi = pasangan `(Kontak Peserta, Event ID)`. Kandidat untuk event $E_t$ = seluruh peserta historis dengan $\ge 1$ registrasi *strictly before* cutoff event $E_t$. Label `1` jika terdaftar di $E_t$, `0` jika tidak.
3. **Anti-Leakage Features:** Fitur dihitung *strictly before* cutoff event $E_t$ (frekuensi historis, recency, riwayat & rasio kecocokan `Format`, kecocokan `Source ToR`, fitur event target yang diketahui sebelum undangan, serta fitur `Lokasi Domain Peserta` bila tersedia).
4. **Chronological Split & Metrics:** Time-based split per event (event lama -> train, terbaru -> test; seluruh kandidat 1 event di partisi yang sama). Evaluasi pada kandidat & cutoff identik memakai `Precision@K`, `Recall@K` (per event + rata-rata), dan `PR-AUC` sebagai pelengkap.
5. **Baseline + Model + 1 Iterasi:**
   - **Baseline:** Rule-based sederhana (frekuensi historis + tie-breaker recency).
   - **Model Pembanding:** Pipeline `scikit-learn` (mis. `LogisticRegression`), fit hanya pada train.
   - **Iterasi (min. 1):** Perbaikan fitur/sinyal atau model (mis. format-match / tree-based) dengan perbandingan metrik before vs after pada split identik.
6. **Explainability, Error Analysis & Export:** Contoh peringkat Top-K 1 event + alasan berbasis data, analisis FP/FN, simpan model + preprocessing (`.pkl`) + uji konsistensi skor setelah reload, serta fungsi inference untuk input karakteristik event baru.

## 3. DOs & DON'Ts

### DO
- Gunakan `Kontak Peserta` (`Gxxxx`) hanya sebagai kunci join & pelaporan hasil; keluarkan dari fitur model.
- Tetapkan cutoff waktu prediksi secara eksplisit dan konsisten untuk setiap event evaluasi.
- Tangani edge case metrik (`jumlah kandidat < K`, `jumlah positif == 0`) secara eksplisit.
- Jelaskan keterbatasan data apa adanya: registrasi != kehadiran, tidak mendaftar != tidak berminat, peserta baru (cold-start) berada di luar cakupan pool historis.
- Kunci `random_state` agar hasil 100% reproducible.
- Jaga struktur repo tetap bersih untuk GitHub (`.gitignore` aktif, path relatif, tanpa file sementara/secret, notebook siap dijalankan ulang dari awal di Colab).

### DON'T
- **JANGAN commit kredensial/token atau file sampah** (`.ipynb_checkpoints/`, `__pycache__/`, file cache).
- **JANGAN Data Leakage:** Dilarang fit encoder/imputer/scaler di seluruh data, dilarang memakai `Participant Count`, `Repeat Guests in Event`, atau data registrasi setelah cutoff event target.
- **JANGAN pakai `Approval Status` sebagai target/fitur** (seluruh baris bernilai `approved`).
- **JANGAN pakai pengenal mentah** (`Nama Peserta`, `Kontak Peserta`) sebagai fitur prediktif.
- **JANGAN mengarang atribut yang tidak ada di data** (misal menyebut profesi *engineer/developer* atau status *hadir* di alasan rekomendasi).
- **JANGAN over-engineering:** Tidak perlu deep learning/PyTorch, FastAPI/deployment, hyperparameter grid raksasa, atau abstraksi OOP yang tidak diminta Milestone 1.
