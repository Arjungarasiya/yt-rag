# YouTube Video Q&A (RAG)

Paste a YouTube link, load the video, and chat with it. The app fetches the transcript,
splits it into timestamped chunks, retrieves the most relevant chunks for your question,
and asks an LLM to answer using only that context. Every answer comes with clickable
timestamps that jump to the exact moment in the video.

## How it works
1. **Transcript:** `youtube-transcript-api` fetches captions (English / Hindi).
2. **Chunking:** captions are grouped into ~800-character chunks with start timestamps.
3. **Retrieval:** Gemini embeddings + FAISS vector search find the top 4 chunks for the question.
4. **Generation:** Gemini (or Groq) answers strictly from the retrieved context.
5. **UI:** Streamlit chat interface with the video player and source timestamps.

## Tech stack
Python, Streamlit, LangChain, FAISS, Google Gemini API (optional: Groq)

## Run locally
```bash
git clone https://github.com/Arjungarasiya/yt-rag.git
cd yt-rag
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
```

Create a `.env` file (see `.env.example`):
```
GOOGLE_API_KEY=your_gemini_key
```

Start the app:
```bash
python -m streamlit run app.py
```

## Notes
- The video must have captions (subtitles) available.
- Never commit your `.env` file. It is listed in `.gitignore`.

## Roadmap
- Chat memory for follow-up questions
- Docker image and AWS deployment