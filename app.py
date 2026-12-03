"""
PustakaBot – Asisten Layanan Perpustakaan (Proyek UAS Sains Data)
Diadaptasi dari starter template chatbot Multazam (Streamlit + Gemini + LangChain).

Cara jalankan : streamlit run app.py

Perubahan utama dari template:
  - SystemMessage -> persona asisten perpustakaan + aturan anti-halusinasi
  - RAG: jawaban diambil dari dokumen di folder knowledge/ (lihat rag.py)
  - Sumber jawaban ditampilkan di bawah setiap balasan
  - Quick prompts, tombol reset chat, waktu respons per jawaban
"""
import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

import rag

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
CACHE_DIR = BASE_DIR / ".index_cache"
load_dotenv(BASE_DIR / ".env")  # menggantikan parser .env manual di template (aman bila file tidak ada)

QUICK_PROMPTS = [  # (ikon Material, pertanyaan)
    (":material/schedule:", "Jam layanan perpustakaan kapan saja?"),
    (":material/badge:", "Bagaimana cara menjadi anggota perpustakaan?"),
    (":material/menu_book:", "Bagaimana aturan peminjaman dan pengembalian buku?"),
    (":material/task:", "Bagaimana cara menyerahkan tugas akhir ke perpustakaan?"),
    (":material/meeting_room:", "Bagaimana cara memakai meeting room?"),
    (":material/article:", "Bagaimana cara mengakses jurnal Scopus?"),
]
AVATAR = {"user": ":material/person:", "assistant": ":material/local_library:"}
FALLBACK_ANSWER = "Maaf, saya belum bisa menjawab pertanyaan itu. Silakan hubungi petugas perpustakaan."


# ponytail: Streamlit menyalin secret level-atas (secrets.toml / Streamlit Cloud) ke os.environ
API_KEY = os.getenv("GEMINI_API_KEY")
CHAT_MODEL = os.getenv("GEMINI_MODEL", rag.DEFAULT_CHAT_MODEL)
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", rag.DEFAULT_EMBED_MODEL)
THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", rag.DEFAULT_THINKING_LEVEL)

st.set_page_config(page_title="PustakaBot · Asisten perpustakaan", page_icon=":material/local_library:")
st.title("PustakaBot", icon=":material/local_library:")
st.caption(f"Asisten layanan {rag.LIBRARY_NAME} — menjawab berdasarkan panduan resmi di lib.unri.ac.id.")

if not API_KEY:
    st.error("GEMINI_API_KEY belum diatur. Salin `.env.example` menjadi `.env`, lalu isi API key-nya.")
    st.stop()


# ---------------------------------------------------------------------------
# Resource yang di-cache (dibuat sekali, dipakai ulang di setiap rerun)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Menyiapkan basis pengetahuan dari dokumen… (pertama kali bisa beberapa menit)")
def get_knowledge_base(signature: str, api_key: str, embed_model: str) -> rag.KnowledgeBase:
    # `signature` hanya kunci cache: berubah otomatis saat file di knowledge/ ditambah/diubah.
    embeddings = rag.make_embeddings(api_key, embed_model)
    return rag.build_knowledge_base(KNOWLEDGE_DIR, embeddings, embed_model, CACHE_DIR)


try:
    kb = get_knowledge_base(rag.folder_signature(KNOWLEDGE_DIR), API_KEY, EMBED_MODEL)
except Exception as exc:
    st.error(f"Gagal membangun basis pengetahuan. {rag.friendly_error(exc)}")
    with st.expander("Detail error dari API"):
        st.code(str(exc)[:2000])
    st.stop()

if kb.store is None:
    st.error("Belum ada dokumen yang bisa dibaca di folder `knowledge/` (PDF, DOCX, MD, atau TXT).")
    for issue in kb.issues:
        st.caption(f":material/warning: {issue}")
    st.stop()

llm = rag.make_llm(API_KEY, CHAT_MODEL, THINKING_LEVEL)

# ---------------------------------------------------------------------------
# State percakapan
#   chat_history : list HumanMessage/AIMessage (SystemMessage dibuat per giliran di rag.py)
#   meta         : indeks pesan AI -> {"sources": [...], "elapsed": detik}
# ---------------------------------------------------------------------------
st.session_state.setdefault("chat_history", [])
st.session_state.setdefault("meta", {})


def reset_chat() -> None:
    st.session_state.chat_history = []
    st.session_state.meta = {}


def queue_prompt(prompt: str) -> None:
    st.session_state.pending_prompt = prompt


def render_meta(meta: dict) -> None:
    with st.expander(f"Sumber dokumen ({len(meta['sources'])})", icon=":material/menu_book:"):
        for n, s in enumerate(meta["sources"], 1):
            st.markdown(f"**[{n}] {s['label']}** :gray-badge[kemiripan {s['score']:.2f}]")
            st.caption(s["excerpt"])
    ttft = meta.get("first_token")
    extra = f" · kata pertama muncul {ttft:.1f} detik" if ttft is not None else ""
    st.caption(f":material/timer: total {meta['elapsed']:.1f} detik{extra}")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Basis pengetahuan", icon=":material/library_books:")
    st.markdown(f":green-badge[{len(kb.files)} dokumen] :gray-badge[{kb.n_chunks} potongan teks]")
    if kb.sample_files:
        st.warning(
            "Ganti dengan dokumen resmi perpustakaan sebelum uji coba ke pengguna.",
            title="Masih memakai dokumen CONTOH (fiktif)",
            icon=":material/warning:",
        )
    with st.expander("Daftar dokumen", icon=":material/folder_open:"):
        for f in kb.files:
            st.caption(f":material/description: {f}")
    for issue in kb.issues:
        st.caption(f":material/warning: {issue}")

    st.button("Reset percakapan", icon=":material/restart_alt:", width="stretch", on_click=reset_chat)
    st.caption(f"Model: `{CHAT_MODEL}`")

# ---------------------------------------------------------------------------
# Tampilkan riwayat chat
# ---------------------------------------------------------------------------
history = st.session_state.chat_history
for i, msg in enumerate(history):
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role, avatar=AVATAR[role]):
        st.markdown(msg.text)
        if role == "assistant":
            render_meta(st.session_state.meta[i])

# Quick prompts hanya muncul saat percakapan masih kosong.
# Dibungkus st.empty() supaya langsung hilang begitu pertanyaan pertama dikirim.
pending = st.session_state.pop("pending_prompt", None)
quick_slot = st.empty()
if not history and pending is None:
    with quick_slot.container():
        st.markdown("**Coba tanyakan:**")
        cols = st.columns(2)
        for i, (icon, q) in enumerate(QUICK_PROMPTS):
            cols[i % 2].button(
                q, key=f"quick_{i}", icon=icon, width="stretch", on_click=queue_prompt, args=(q,)
            )

user_prompt = st.chat_input("Tanya seputar layanan perpustakaan…", max_chars=1000) or pending
if not user_prompt or not user_prompt.strip():
    st.stop()
user_prompt = user_prompt.strip()
quick_slot.empty()

with st.chat_message("user", avatar=AVATAR["user"]):
    st.markdown(user_prompt)

# ---------------------------------------------------------------------------
# Retrieval -> susun pesan -> Gemini (streaming)
# ---------------------------------------------------------------------------
timing: dict = {}


def timed(stream):
    """Catat kapan potongan teks pertama datang (time-to-first-token)."""
    for piece in stream:
        timing.setdefault("first_token", time.perf_counter())
        yield piece


with st.chat_message("assistant", avatar=AVATAR["assistant"]):
    start = time.perf_counter()
    try:
        with st.spinner("Mencari di dokumen…"):
            hits = kb.store.similarity_search_with_score(rag.build_search_query(history, user_prompt), k=rag.TOP_K)
        messages = rag.build_messages(history, user_prompt, [doc for doc, _ in hits])
        answer = st.write_stream(timed(rag.stream_answer(llm, messages)))
    except Exception as exc:
        st.error(rag.friendly_error(exc))
        st.stop()  # riwayat tidak diubah, pengguna bisa mencoba lagi

    if not isinstance(answer, str) or not answer.strip():
        answer = FALLBACK_ANSWER
        st.markdown(answer)

    meta = {
        "sources": rag.summarize_sources(hits),
        "elapsed": time.perf_counter() - start,
        "first_token": timing["first_token"] - start if "first_token" in timing else None,
    }
    render_meta(meta)

# Simpan pasangan tanya-jawab sekaligus agar riwayat selalu berpasangan
history.append(HumanMessage(content=user_prompt))
history.append(AIMessage(content=answer))
st.session_state.meta[len(history) - 1] = meta
