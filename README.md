# KiddoAI — Intelligent Personalized Learning Companion

**Learn • Explore • Imagine • Grow**

A local Streamlit learning companion powered by your existing Ollama model `qwen3:0.6b`.

## Dashboards

1. Home Dashboard
2. AI Tutor
3. Textbook Library (PDF upload)
4. Smart Learning (TF-IDF retrieval + Ollama explanation)
5. Quiz Centre
6. Learning Activities
7. YouTube Learning (embedded videos with a YouTube Data API key)
8. Settings

## Requirements

- Windows 10/11
- Python 3.10 or newer (Python 3.11 is a good choice for broad package compatibility)
- VS Code
- Ollama installed and running
- Model already installed: `qwen3:0.6b`

## Run in VS Code (Windows PowerShell)

Open this folder in VS Code. Open **Terminal → New Terminal**, then run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
ollama list
ollama run qwen3:0.6b
```

The last command opens Ollama chat. Type `/bye` to leave it. Keep the Ollama app/service running.

In the same activated terminal, start KiddoAI:

```powershell
python -m streamlit run app.py
```

Your browser should open at:

`http://localhost:8501`

If PowerShell blocks activation, use this once in the terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

You can also double-click `run_windows.bat` after installing the dependencies.

## First use

1. Open **Textbook Library**.
2. Upload a text-based PDF textbook.
3. Click **Process filename.pdf**.
4. Open **Smart Learning**.
5. Enter `Photosynthesis` and click **Find textbook paragraphs**.
6. Review the retrieved paragraphs.
7. Click **Explain this topic with KiddoAI**.
8. Generate a quiz and open Quiz Centre.
9. Open Learning Activities for a hands-on suggestion.
10. Open YouTube Learning to search for lesson videos.

## YouTube video display setup

To display actual playable YouTube video cards inside the app, add a YouTube Data API v3 key:

1. Open Google Cloud Console: https://console.cloud.google.com/
2. Create/select a project.
3. Enable **YouTube Data API v3**.
4. Create an API key under APIs & Services → Credentials.
5. Copy `.env.example` to `.env`.
6. Put your key after `YOUTUBE_API_KEY=` in `.env`.
7. Restart Streamlit.

Without the API key, KiddoAI displays a direct YouTube search link instead of embedded results. The rest of the application works without a YouTube key.

## How the textbook workflow works

- PDF text is extracted using `pypdf`.
- The text is split into overlapping passages.
- A TF-IDF vectorizer indexes the passages.
- A query retrieves the closest matching paragraphs.
- The retrieved paragraphs are included in the prompt sent to Ollama.
- Ollama generates a child-friendly explanation, quiz, and learning activity.

This is a lightweight local retrieval pipeline suitable for a quick prototype. It uses keyword/statistical retrieval rather than a neural embedding model.

## Important notes

- The app does not require a login.
- PDF text extraction works best with selectable-text PDFs. Scanned PDFs need OCR before upload.
- Uploaded PDFs are processed in the current Streamlit session; restart/refreshing the app may require uploading them again.
- YouTube search requires an internet connection and sends the search topic to YouTube.
- Ollama must be running locally. The app does not download another language model.
- For a child-facing real deployment, add adult supervision, age-appropriate content controls, privacy review, and a curated video allowlist.

## Troubleshooting

**`ollama` is not recognized**
- Open the Ollama desktop app, or add its install folder to Windows PATH.
- Test `ollama list` in a new terminal.

**Model not found**
- Run `ollama list` and confirm `qwen3:0.6b` appears exactly.
- If it is missing, run `ollama pull qwen3:0.6b` (only if you choose to download it).

**Port 8501 is busy**
```powershell
python -m streamlit run app.py --server.port 8502
```

**PDF has no text**
- It may be a scanned image PDF. Use an OCR/text-searchable copy.
