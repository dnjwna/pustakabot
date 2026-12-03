"""
Mengambil halaman panduan Perpustakaan Universitas Riau (lib.unri.ac.id) dan menyimpannya
sebagai Markdown di sumber_mentah/unri/. Hasilnya adalah BAHAN MENTAH untuk menyusun
knowledge/perpustakaan_unri.md (versi kurasi yang dipakai PustakaBot), bukan dipakai langsung.

Jalankan di laptop sendiri (butuh internet):
  pip install -r requirements.txt
  python scrape_unri.py              # ambil semua halaman di PAGES
  python scrape_unri.py --dry-run    # cek hasil ekstraksi tanpa menulis file
  python scrape_unri.py --no-pdf     # jangan unduh PDF yang ditautkan di halaman

Setelah selesai:
  - Baca ringkasan di terminal. Halaman berstatus "PERIKSA" perlu dicek manual
    (teks terlalu pendek, biasanya karena panduannya berupa gambar/infografis).
  - Buka sumber_mentah/unri/*.md dan pastikan isinya benar sebelum dipakai uji coba.
  - Dokumen CONTOH (fiktif) dipindah otomatis ke arsip_contoh/ supaya tidak tercampur.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup, Tag

BASE_URL = "https://lib.unri.ac.id"
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "sumber_mentah" / "unri"  # bahan mentah; yang dipakai bot: knowledge/perpustakaan_unri.md
ARCHIVE_DIR = BASE_DIR / "arsip_contoh"
USER_AGENT = "PustakaBot-UAS-SainsData/1.0 (tugas kuliah; membaca halaman panduan publik)"
DELAY_SECONDS = 1.5          # jeda antar request agar sopan ke server perpustakaan
TIMEOUT_SECONDS = 20
MIN_TEXT_CHARS = 300         # di bawah ini halaman ditandai PERIKSA
MAX_PDF_BYTES = 20 * 1024 * 1024

# nama file -> path halaman (dari menu "Panduan" di https://lib.unri.ac.id/#panduan)
PAGES = {
    "tata_tertib_pelayanan": "/tata-tertib-pelayanan-perpustakaan/",
    "panduan_perpustakaan_unri": "/panduan-perpustakaan-unri/",
    "panduan_keanggotaan": "/panduan-keanggotaan/",
    "panduan_layanan_sirkulasi": "/panduan-layanan-sirkulasi/",
    "tarif_layanan": "/tarif-layanan/",
    "penyerahan_tugas_akhir": "/penyerahan-tugas-akhir/",
    "panduan_koleksi": "/panduan-koleksi/",
    "panduan_akses_internet": "/panduan-akses-internet/",
    "panduan_portal_sni_corner": "/panduan-portal-sni-corner/",
    "panduan_layanan_meeting_room": "/panduan-layanan-meeting-room/",
    "panduan_studio_podcast": "/panduan-studio-podcast/",
    "panduan_zotero": "/panduan-zotero/",
    "panduan_mendeley": "/panduan-menggunakan-medeley/",
    "panduan_akses_scopus": "/panduan-jurnal-langganan/",
    "panduan_akses_heinonline": "/panduan-jurnal-langganan-2/",
    "panduan_akses_proquest": "/panduan-jurnal-langganan-3/",
    "panduan_akses_emerald": "/panduan-jurnal-langganan-4/",
    "ebook_langganan": "/ebook-langganan/",
    "jurnal_langganan": "/jurnal-langganan/",
    "faq": "/frequently-asked-questions-faq/",
}

# Kandidat wadah isi utama (WordPress / Elementor), dicoba berurutan.
CONTENT_SELECTORS = [
    ".entry-content",
    "[data-elementor-type='wp-page']",
    "[data-elementor-type='wp-post']",
    "article",
    "main",
    "#content",
]
NOISE_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "iframe", "svg", "button"]
NOISE_CLASS = re.compile(r"(sharedaddy|share-buttons|jp-relatedposts|related-posts|comment-respond|breadcrumb|sidebar)", re.I)
BLOCK_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr", "pre", "blockquote", "dt", "dd"]
JAM_PATTERN = re.compile(r"jam\s+(layanan|buka|operasional|pelayanan)", re.I)


@dataclass
class Result:
    name: str
    url: str
    status: str          # OK / PERIKSA / GAGAL / DILEWATI
    chars: int = 0
    images: int = 0
    note: str = ""


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "id,en;q=0.8"})
    return s


def load_robots() -> RobotFileParser | None:
    rp = RobotFileParser(BASE_URL + "/robots.txt")
    try:
        rp.read()
        return rp
    except Exception:  # robots.txt tidak bisa dibaca -> tidak ada larangan yang diketahui
        return None


def fetch(session: requests.Session, url: str) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            resp = session.get(url, timeout=TIMEOUT_SECONDS)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            time.sleep(DELAY_SECONDS * (attempt + 2))
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# HTML -> Markdown
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = " ".join(text.split())
    return re.sub(r"\s+([.,;:!?)])", r"\1", text)  # "anggota ." -> "anggota."


def page_title(soup: BeautifulSoup) -> str:
    h1 = soup.find("h1")
    if h1 and clean_text(h1.get_text()):
        return clean_text(h1.get_text())
    if soup.title and soup.title.string:
        return clean_text(soup.title.string.split("|")[0].split("–")[0])
    return "Tanpa judul"


def pick_content(soup: BeautifulSoup) -> tuple[Tag, str]:
    for selector in CONTENT_SELECTORS:
        node = soup.select_one(selector)
        if node and len(node.get_text(strip=True)) >= 50:
            return node, selector
    return (soup.body or soup), "body"


def strip_noise(node: Tag) -> None:
    for tag in node.find_all(NOISE_TAGS):
        tag.decompose()
    for tag in node.find_all(class_=NOISE_CLASS):
        tag.decompose()


def inline_links(node: Tag, page_url: str) -> list[str]:
    """Ganti <a> dengan 'teks (url)' agar tautan penting (e-form, portal) ikut tersimpan."""
    pdfs = []
    for a in node.find_all("a", href=True):
        href = urljoin(page_url, a["href"].strip())
        if not href.startswith("http"):
            continue
        if urlparse(href).path.lower().endswith(".pdf"):
            pdfs.append(href)
        text = clean_text(a.get_text(" "))
        if text and href.rstrip("/") != text.rstrip("/"):
            a.replace_with(f"{text} ({href})")
        elif not text:
            a.replace_with(href)
    return sorted(set(pdfs))


def to_markdown(node: Tag, title: str = "") -> str:
    lines: list[str] = []
    for el in node.find_all(BLOCK_TAGS):
        if el.find_parent(BLOCK_TAGS) is not None:  # sudah tercakup oleh blok induknya
            continue
        if el.name == "tr":
            cells = [clean_text(c.get_text(" ")) for c in el.find_all(["td", "th"])]
            text = " | ".join(c for c in cells if c)
        else:
            text = clean_text(el.get_text(" "))
        if not text:
            continue
        if el.name[0] == "h":
            if text.casefold() == title.casefold():  # judul halaman sudah ditulis di atas
                continue
            level = min(int(el.name[1]) + 1, 6)  # judul halaman sudah pakai '#'
            lines.append("\n" + "#" * level + " " + text)
        elif el.name in ("li", "dd"):
            lines.append("- " + text)
        else:
            lines.append(text)

    # buang baris duplikat berurutan (Elementor sering mengulang judul)
    deduped = [ln for i, ln in enumerate(lines) if i == 0 or ln.strip() != lines[i - 1].strip()]
    markdown = "\n".join(deduped).strip()

    # cadangan: jika struktur blok gagal menangkap sebagian besar teks, pakai teks mentah
    raw = node.get_text("\n", strip=True)
    if len(markdown) < 0.5 * len(clean_text(raw)):
        markdown = "\n".join(clean_text(ln) for ln in raw.splitlines() if clean_text(ln))
    return markdown


def render(title: str, url: str, body: str) -> str:
    today = dt.date.today().isoformat()
    return f"# {title}\n\nSumber: {url} (diambil {today})\n\n{body}\n"


def extract_jam_layanan(soup: BeautifulSoup) -> str | None:
    """Cari blok 'Jam Layanan' di halaman beranda."""
    for tag in soup.find_all(["script", "style", "noscript"]):
        tag.decompose()
    for text_node in soup.find_all(string=JAM_PATTERN):
        block = text_node.parent
        # naik ke wadah yang cukup besar untuk memuat jadwal, tapi bukan seluruh halaman
        while block is not None and len(clean_text(block.get_text(" "))) < 80:
            block = block.parent
        if block is None:
            continue
        text = block.get_text("\n", strip=True)
        if 80 <= len(text) <= 2000:
            return "\n".join(clean_text(ln) for ln in text.splitlines() if clean_text(ln))
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def scrape_page(session, robots, name, path, dry_run, with_pdf) -> Result:
    url = urljoin(BASE_URL, path)
    if robots is not None and not robots.can_fetch(USER_AGENT, url):
        return Result(name, url, "DILEWATI", note="dilarang robots.txt")
    try:
        resp = fetch(session, url)
    except requests.RequestException as exc:
        return Result(name, url, "GAGAL", note=str(exc)[:80])

    soup = BeautifulSoup(resp.text, "html.parser")
    title = page_title(soup)
    node, selector = pick_content(soup)
    strip_noise(node)
    images = len(node.find_all("img"))
    pdfs = inline_links(node, url)
    body = to_markdown(node, title)

    status, notes = "OK", [f"wadah {selector}"]
    if len(body) < MIN_TEXT_CHARS:
        status = "PERIKSA"
        notes.append("teks pendek" + (f", {images} gambar (mungkin infografis → OCR/ketik ulang)" if images else ""))

    if not dry_run:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"{name}.md").write_text(render(title, url, body), encoding="utf-8")
        if with_pdf:
            for pdf_url in pdfs:
                if pdf_url not in _downloaded_pdfs:  # PDF yang sama bisa ditautkan di banyak halaman
                    _downloaded_pdfs.add(pdf_url)
                    notes.append(download_pdf(session, pdf_url))
    elif pdfs:
        notes.append(f"{len(pdfs)} PDF ditautkan")
    return Result(name, url, status, len(body), images, "; ".join(notes))


_downloaded_pdfs: set[str] = set()


def download_pdf(session: requests.Session, pdf_url: str) -> str:
    filename = Path(urlparse(pdf_url).path).name or "dokumen.pdf"
    target = OUT_DIR / filename
    try:
        time.sleep(DELAY_SECONDS)
        resp = session.get(pdf_url, timeout=TIMEOUT_SECONDS * 3, stream=True)
        resp.raise_for_status()
        size = 0
        with target.open("wb") as f:
            for chunk in resp.iter_content(64 * 1024):
                size += len(chunk)
                if size > MAX_PDF_BYTES:
                    raise ValueError("PDF lebih dari 20 MB")
                f.write(chunk)
        return f"PDF {filename} diunduh"
    except Exception as exc:
        target.unlink(missing_ok=True)
        return f"PDF {filename} gagal ({str(exc)[:60]})"


def scrape_jam_layanan(session, dry_run) -> Result:
    url = BASE_URL + "/"
    try:
        soup = BeautifulSoup(fetch(session, url).text, "html.parser")
    except requests.RequestException as exc:
        return Result("jam_layanan", url, "GAGAL", note=str(exc)[:80])
    text = extract_jam_layanan(soup)
    if not text:
        return Result("jam_layanan", url, "PERIKSA", note="blok 'Jam Layanan' tidak ditemukan; tulis manual")
    if not dry_run:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "jam_layanan.md").write_text(render("Jam Layanan Perpustakaan UNRI", url, text), encoding="utf-8")
    return Result("jam_layanan", url, "OK", len(text), note="dari beranda")


def archive_sample_docs() -> list[str]:
    moved = []
    for path in (BASE_DIR / "knowledge").glob("CONTOH_*"):
        ARCHIVE_DIR.mkdir(exist_ok=True)
        shutil.move(str(path), ARCHIVE_DIR / path.name)
        moved.append(path.name)
    return moved


def main() -> int:
    parser = argparse.ArgumentParser(description="Scrape panduan Perpustakaan UNRI ke sumber_mentah/unri/")
    parser.add_argument("--dry-run", action="store_true", help="tampilkan hasil tanpa menulis file")
    parser.add_argument("--no-pdf", action="store_true", help="jangan unduh PDF yang ditautkan")
    args = parser.parse_args()

    session = make_session()
    robots = load_robots()
    results = [scrape_jam_layanan(session, args.dry_run)]
    for i, (name, path) in enumerate(PAGES.items(), 1):
        time.sleep(DELAY_SECONDS)
        res = scrape_page(session, robots, name, path, args.dry_run, not args.no_pdf)
        results.append(res)
        print(f"[{i:2}/{len(PAGES)}] {res.status:8} {name}")

    print(f"\n{'STATUS':8}  {'KARAKTER':>8}  {'GAMBAR':>6}  FILE / CATATAN")
    for r in results:
        print(f"{r.status:8}  {r.chars:8}  {r.images:6}  {r.name}.md  {r.note}")

    ok = [r for r in results if r.status in ("OK", "PERIKSA")]
    check = [r for r in results if r.status == "PERIKSA"]
    failed = [r for r in results if r.status in ("GAGAL", "DILEWATI")]
    print(f"\n{len(ok)} halaman tersimpan, {len(check)} perlu diperiksa, {len(failed)} gagal/dilewati.")

    if args.dry_run:
        print("Mode --dry-run: tidak ada file yang ditulis.")
    elif ok:
        moved = archive_sample_docs()
        if moved:
            print(f"Dokumen contoh dipindah ke {ARCHIVE_DIR.name}/: {', '.join(moved)}")
        print(f"Hasil ada di {OUT_DIR.relative_to(BASE_DIR)}/. Periksa isinya, lalu jalankan ulang aplikasi.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
