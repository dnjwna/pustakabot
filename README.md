# PustakaBot – Asisten Layanan Perpustakaan

Proyek UAS Sains Data. Diadaptasi dari starter template chatbot **Multazam** (Streamlit + Gemini + LangChain), ditambah RAG supaya jawaban berasal dari dokumen resmi perpustakaan.

## Menjalankan

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # lalu isi GEMINI_API_KEY
streamlit run app.py
```

## Struktur

| File | Isi |
|---|---|
| `app.py` | UI Streamlit: chat, riwayat, quick prompts, reset, sumber jawaban, waktu respons |
| `rag.py` | Baca dokumen → chunk → embedding → retrieval → susun prompt → panggil Gemini |
| `evaluate.py` | Uji akurasi & waktu respons dengan daftar pertanyaan (indikator keberhasilan LKM) |
| `knowledge/` | Dokumen basis pengetahuan (PDF, DOCX, MD, TXT) |
| `tests/pertanyaan_uji.csv` | Contoh pertanyaan uji |

## Basis pengetahuan: panduan Perpustakaan UNRI

Bot hanya membaca `knowledge/perpustakaan_unri.md`: ringkasan kurasi dari situs lib.unri.ac.id,
Buku Panduan Perpustakaan UR (±2020), Panduan Akses E-Journal (April 2026), dan Tarif Layanan (PMK 47/2015).
Info yang tidak relevan untuk chatbot (sejarah, struktur organisasi, sasaran mutu, kutipan) sengaja dibuang,
dan topik yang tidak ada di sumber resmi dicatat di bagian "Informasi yang belum tersedia".
Bahan mentahnya (hasil scraping + PDF) ada di `sumber_mentah/unri/`.

### Bahan mentah

Sumber data diambil dari menu Panduan di https://lib.unri.ac.id/#panduan.

```bash
python scrape_unri.py --dry-run   # cek dulu hasil ekstraksi
python scrape_unri.py             # simpan ke sumber_mentah/unri/
```

Halaman berstatus `PERIKSA` biasanya berisi infografis (gambar) sehingga teksnya tidak terbaca;
ketik ulang isinya ke file `.md` di `sumber_mentah/unri/`. Baca semua hasil sebelum uji coba.
Daftar halaman ada di `PAGES` dalam `scrape_unri.py`.

## Mengganti dokumen (manual)

1. Masukkan dokumen resmi perpustakaan ke `knowledge/`.
2. Jalankan ulang aplikasi; indeks dibangun ulang otomatis bila isi folder berubah (cache di `.index_cache/`).

PDF hasil scan tidak punya lapisan teks; aplikasi menampilkan peringatan di sidebar. Lakukan OCR dulu atau ketik ulang bagian pentingnya ke file `.md`.

## Pengujian (indikator keberhasilan)

```bash
python evaluate.py                     # -> hasil_uji.csv (jawaban, sumber, waktu)
# isi kolom `benar` dengan 1/0 secara manual
python evaluate.py --nilai hasil_uji.csv
```

`tests/pertanyaan_uji.csv` mencakup enam kategori di petunjuk pengujian UAS. Baris dengan `sesi` yang sama
dijalankan sebagai satu percakapan (multi-turn). `--nilai` menampilkan akurasi total dan per kategori.

Target LKM: akurasi ≥ 80% dari ≥ 30 pertanyaan, rata-rata waktu ≤ 10 detik.

## Perbedaan dari template dosen

- `.env` dibaca dengan `python-dotenv` (template lama error kalau `.env` tidak ada). Di Streamlit Cloud, isi `GEMINI_API_KEY` di Secrets (otomatis jadi environment variable).
- API key dioper eksplisit ke Gemini; `GROQ_API_KEY` dan `SERPAPI_API_KEY` yang tidak dipakai dihapus.
- SystemMessage tidak disimpan di riwayat, tapi dibuat ulang tiap giliran karena berisi konteks dokumen yang berbeda per pertanyaan.
- Riwayat yang dikirim ke model dibatasi 10 pesan terakhir supaya hemat token.
- Jawaban di-*stream* (`st.write_stream`) sehingga teks muncul bertahap.
