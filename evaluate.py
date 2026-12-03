"""
Pengujian PustakaBot terhadap daftar pertanyaan uji (indikator keberhasilan di LKM).

Menjalankan setiap pertanyaan, mencatat jawaban bot, sumber, dan waktu respons ke CSV.
Waktu dicatat per tahap agar sumber keterlambatan bisa dilacak:
  waktu_retrieval     embedding pertanyaan + pencarian potongan dokumen
  waktu_kata_pertama  dari awal sampai potongan jawaban pertama datang (yang dirasakan pengguna)
  waktu_llm           pemanggilan Gemini sampai jawaban selesai
  waktu_detik         total (retrieval + LLM)
Kolom `benar` dikosongkan untuk dinilai manual (1 = sesuai dokumen, 0 = tidak).
Setelah dinilai, jalankan dengan --nilai untuk menghitung akurasi.

Cara pakai:
  python evaluate.py                                   # uji tests/pertanyaan_uji.csv -> hasil_uji.csv
  python evaluate.py --input soal.csv --output out.csv --delay 4
  python evaluate.py --nilai hasil_uji.csv             # hitung akurasi & rata-rata waktu

Format CSV input: kolom `pertanyaan` (wajib) dan `jawaban_acuan` (opsional).
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

import rag

BASE_DIR = Path(__file__).resolve().parent

TARGET_AKURASI = 0.80
TARGET_WAKTU = 10.0  # detik
TIMING_COLUMNS = [
    ("waktu_retrieval", "Retrieval"),
    ("waktu_kata_pertama", "Kata pertama"),
    ("waktu_llm", "LLM"),
    ("waktu_detik", "Total"),
]


def print_timing_summary(rows: list[dict]) -> None:
    """Rata-rata, median, p90, maksimum per tahap. Baris ERROR dan kolom kosong dilewati."""
    ok = [r for r in rows if not (r.get("jawaban_bot") or "").startswith("ERROR")]
    print(f"\n{'Tahap':13} {'rata2':>6} {'median':>6} {'p90':>6} {'maks':>6}  (detik, n={len(ok)})")
    for col, label in TIMING_COLUMNS:
        vals = sorted(float(r[col]) for r in ok if (r.get(col) or "").strip())
        if not vals:
            continue
        p90 = vals[max(0, -(-9 * len(vals) // 10) - 1)]  # nearest-rank
        print(f"{label:13} {statistics.mean(vals):6.2f} {statistics.median(vals):6.2f} {p90:6.2f} {vals[-1]:6.2f}")
    total = [float(r["waktu_detik"]) for r in ok if (r.get("waktu_detik") or "").strip()]
    if total:
        avg, slow = statistics.mean(total), sum(t > TARGET_WAKTU for t in total)
        print(f"Target rata-rata total ≤ {TARGET_WAKTU:.0f} s -> {'TERCAPAI' if avg <= TARGET_WAKTU else 'BELUM'} "
              f"({slow}/{len(total)} pertanyaan di atas {TARGET_WAKTU:.0f} s)")


def run_test(input_path: Path, output_path: Path, delay: float) -> int:
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY belum diatur di .env", file=sys.stderr)
        return 1
    chat_model = os.getenv("GEMINI_MODEL", rag.DEFAULT_CHAT_MODEL)
    embed_model = os.getenv("GEMINI_EMBED_MODEL", rag.DEFAULT_EMBED_MODEL)

    with input_path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("pertanyaan") or "").strip()]
    if not rows:
        print(f"Tidak ada pertanyaan di {input_path} (butuh kolom 'pertanyaan').", file=sys.stderr)
        return 1

    kb = rag.build_knowledge_base(
        BASE_DIR / "knowledge", rag.make_embeddings(api_key, embed_model), embed_model, BASE_DIR / ".index_cache"
    )
    if kb.store is None:
        print("Folder knowledge/ kosong atau tidak terbaca.", file=sys.stderr)
        return 1
    if kb.sample_files:
        print("PERINGATAN: masih memakai dokumen CONTOH (fiktif).", file=sys.stderr)
    llm = rag.make_llm(api_key, chat_model, os.getenv("GEMINI_THINKING_LEVEL", rag.DEFAULT_THINKING_LEVEL))

    fields = ["no", "pertanyaan", "jawaban_acuan", "jawaban_bot", "sumber",
              *(col for col, _ in TIMING_COLUMNS), "benar"]
    results: list[dict] = []
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for no, row in enumerate(rows, 1):
            question = row["pertanyaan"].strip()
            hits: list = []
            t_retrieved = t_first = None
            stage = "retrieval"
            start = time.perf_counter()
            try:
                hits = kb.store.similarity_search_with_score(question, k=rag.TOP_K)
                t_retrieved = time.perf_counter()
                stage = "llm"
                messages = rag.build_messages([], question, [d for d, _ in hits])
                parts = []
                for piece in rag.stream_answer(llm, messages):  # streaming, sama seperti di aplikasi
                    if t_first is None:
                        t_first = time.perf_counter()
                    parts.append(piece)
                answer = "".join(parts)
            except Exception as exc:
                answer = f"ERROR ({stage}): {rag.friendly_error(exc)}"
            end = time.perf_counter()

            def fmt(seconds: float | None) -> str:
                return f"{seconds:.2f}" if seconds is not None else ""

            result = {
                "no": no,
                "pertanyaan": question,
                "jawaban_acuan": row.get("jawaban_acuan", ""),
                "jawaban_bot": answer,
                "sumber": "; ".join(s["label"] for s in rag.summarize_sources(hits)),
                "waktu_retrieval": fmt(t_retrieved - start if t_retrieved else None),
                "waktu_kata_pertama": fmt(t_first - start if t_first else None),
                "waktu_llm": fmt(end - t_retrieved if t_retrieved else None),
                "waktu_detik": fmt(end - start),
                "benar": "",
            }
            writer.writerow(result)
            results.append(result)
            f.flush()
            print(f"[{no}/{len(rows)}] total {end - start:5.1f}s | retrieval {result['waktu_retrieval'] or '-':>5}s "
                  f"| kata pertama {result['waktu_kata_pertama'] or '-':>5}s  {question[:45]}")
            if delay and no < len(rows):
                time.sleep(delay)  # jeda agar tidak kena rate limit; tidak ikut dihitung

    print_timing_summary(results)
    print(f"Hasil disimpan ke {output_path}. Isi kolom 'benar' (1/0), lalu jalankan --nilai.")
    return 0


def score(graded_path: Path) -> int:
    with graded_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    graded = [r for r in rows if (r.get("benar") or "").strip() in {"0", "1"}]
    if not graded:
        print("Kolom 'benar' belum diisi (gunakan 1 atau 0).", file=sys.stderr)
        return 1

    benar = sum(int(r["benar"]) for r in graded)
    akurasi = benar / len(graded)
    print(f"Dinilai           : {len(graded)} dari {len(rows)} pertanyaan")
    print(f"Akurasi           : {benar}/{len(graded)} = {akurasi:.1%}  "
          f"(target ≥ {TARGET_AKURASI:.0%}) -> {'TERCAPAI' if akurasi >= TARGET_AKURASI else 'BELUM'}")
    print_timing_summary(rows)  # CSV lama tanpa kolom per tahap tetap bisa dibaca (hanya Total)
    if len(graded) < 30:
        print("Catatan: target LKM minimal 30 pertanyaan uji.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Uji akurasi & waktu respons PustakaBot")
    p.add_argument("--input", type=Path, default=BASE_DIR / "tests" / "pertanyaan_uji.csv")
    p.add_argument("--output", type=Path, default=BASE_DIR / "hasil_uji.csv")
    p.add_argument("--delay", type=float, default=2.0, help="jeda antar pertanyaan (detik)")
    p.add_argument("--nilai", type=Path, help="hitung akurasi dari CSV yang sudah dinilai")
    args = p.parse_args()

    if args.nilai:
        return score(args.nilai)
    return run_test(args.input, args.output, args.delay)


if __name__ == "__main__":
    sys.exit(main())
