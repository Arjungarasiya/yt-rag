import os
import re

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from youtube_transcript_api import YouTubeTranscriptApi

load_dotenv(override=True)

DEFAULT_URL = "https://www.youtube.com/watch?v=9ec5kdQm0hQ"

PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant answering questions about a YouTube video.
Use ONLY the transcript context below. If the answer is not in the context,
say "This is not covered in the video." Always answer in clear English.

Context:
{context}

Question: {question}

Answer:"""
)


def get_video_id(url: str) -> str:
    m = re.search(r"(?:v=|youtu\.be/|embed/|shorts/)([A-Za-z0-9_-]{11})", url)
    if not m:
        raise ValueError("Invalid YouTube URL")
    return m.group(1)


def fmt_time(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


@st.cache_resource(show_spinner=False)
def load_embeddings():
    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


@st.cache_resource(show_spinner=False)
def build_index(video_id: str):
    snippets = YouTubeTranscriptApi().fetch(video_id, languages=["en", "hi"]).snippets

    docs, buf, start, size = [], [], 0.0, 0
    for s in snippets:
        if not buf:
            start = s.start
        buf.append(s.text)
        size += len(s.text)
        if size >= 800:
            docs.append(Document(page_content=" ".join(buf), metadata={"start": start}))
            buf, size = [], 0
    if buf:
        docs.append(Document(page_content=" ".join(buf), metadata={"start": start}))

    return FAISS.from_documents(docs, load_embeddings()), len(docs)


def get_llm():
    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq
        return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)
    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
    raise RuntimeError("Add GOOGLE_API_KEY or GROQ_API_KEY in the .env file")


def answer(question: str, store, video_id: str):
    docs = store.as_retriever(search_kwargs={"k": 4}).invoke(question)
    context = "\n\n".join(f"[{fmt_time(d.metadata['start'])}] {d.page_content}" for d in docs)

    reply = (PROMPT | get_llm() | StrOutputParser()).invoke(
        {"context": context, "question": question}
    )

    sources = [
        f"[{fmt_time(d.metadata['start'])}](https://www.youtube.com/watch?v={video_id}&t={int(d.metadata['start'])}s)"
        for d in docs
    ]
    return reply, sources


# ---------------- UI ----------------
st.set_page_config(page_title="YouTube RAG Chat", page_icon="🎬")
st.title("🎬 YouTube Video Q&A (RAG)")

with st.sidebar:
    url = st.text_input("YouTube URL", value=DEFAULT_URL)
    load = st.button("Load video", type="primary")
    if not (os.getenv("GROQ_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        st.warning("Add GOOGLE_API_KEY or GROQ_API_KEY in the .env file")

if load:
    try:
        vid = get_video_id(url)
        with st.spinner("Fetching transcript and building the index..."):
            store, n = build_index(vid)
        st.session_state.update(store=store, vid=vid, messages=[])
        st.sidebar.success(f"Ready! {n} chunks created.")
    except Exception as e:
        st.sidebar.error(f"Error: {e}")

if "vid" in st.session_state:
    st.video(f"https://www.youtube.com/watch?v={st.session_state.vid}")

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    if q := st.chat_input("Ask anything about this video..."):
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                reply, sources = answer(q, st.session_state.store, st.session_state.vid)
            text = reply + "\n\n**Sources:** " + " · ".join(sources)
            st.markdown(text)
        st.session_state.messages.append({"role": "assistant", "content": text})
else:
    st.info("Paste a YouTube URL in the sidebar and click **Load video**.")