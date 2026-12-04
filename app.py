
import os
import re
import hashlib
from pathlib import Path

import streamlit as st
import ollama
import requests
from dotenv import load_dotenv
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3:0.6b")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "").strip()
DATA_DIR = Path("data")
UPLOAD_DIR = DATA_DIR / "textbooks"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="KiddoAI | Learning Companion",
    page_icon="🌈",
    layout="wide"
)

# ==========================================================
# KIDDOAI DESIGN AND TEXT COLOUR SETTINGS
# ==========================================================

st.markdown("""
<style>
:root {
  --plum: #452033;
  --wine: #7d294d;
  --rose: #b85b7c;
  --mauve: #d49aaa;
  --blush: #f7e7e9;
  --cream: #fff8f3;
  --ink: #24151D;
}

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #fff8f3 0%,
        #f8e9eb 52%,
        #f2e4ec 100%
    );
    color: #24151D !important;
}

.block-container {
    padding-top: 1.4rem;
    max-width: 1250px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #452033 0%,
        #59243d 58%,
        #74314f 100%
    );
}

[data-testid="stSidebar"] * {
    color: #fff4f1 !important;
}

/* Hero section */
.hero {
    padding: 1.5rem 1.8rem;
    border-radius: 24px;
    background: linear-gradient(
        110deg,
        #f4d9dd,
        #e8c3cf,
        #d8b3c3
    );
    color: #24151D;
    border: 1px solid #e6c2cc;
    box-shadow: 0 8px 24px rgba(91,39,61,.10);
}

.hero h1 {
    margin: 0;
    font-size: 2.25rem;
    color: #24151D !important;
}

.hero p {
    margin: .35rem 0 0 0;
    font-size: 1.05rem;
    color: #24151D !important;
}

/* Dashboard cards */
.kid-card {
    background: rgba(255,250,247,.94);
    border: 1px solid #e8cbd2;
    border-radius: 18px;
    padding: 16px;
    min-height: 110px;
    box-shadow: 0 5px 16px rgba(91,39,61,.06);
    color: #24151D !important;
}

.kid-card h3,
.kid-card h4,
.kid-card p {
    color: #24151D !important;
}

.small-note {
    color: #75616B;
    font-size: .9rem;
}

/* Buttons */
div.stButton > button {
    border-radius: 12px;
    border: 1px solid #b85b7c;
    color: #ffffff !important;
    background: linear-gradient(
        100deg,
        #7d294d,
        #b85b7c
    );
}

div.stButton > button:hover {
    border-color: #7d294d;
    color: white !important;
    background: #642541;
}

/* Sidebar navigation buttons */
[data-testid="stSidebar"] div.stButton > button {
    text-align: left;
    justify-content: flex-start;
    min-height: 2.65rem;
    border-radius: 12px;
    margin: 2px 0;
    font-weight: 600;
}

[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
    background: linear-gradient(
        100deg,
        #b85b7c,
        #7d294d
    );
    border: 1px solid #e7b7c7;
    color: #fff8f3 !important;
}

[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
    background: rgba(255,248,243,.08);
    border: 1px solid rgba(255,230,237,.18);
    color: #fff4f1 !important;
}

[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
    background: rgba(255,220,230,.18);
    border-color: #d49aaa;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #fff8f3;
    border: 1px solid #e8cbd2;
    padding: 12px;
    border-radius: 16px;
}

/* Chat message cards */
[data-testid="stChatMessage"] {
    background: rgba(255,248,243,.85);
    border: 1px solid #ead4d9;
    border-radius: 16px;
}

/* ==========================================================
   BLACK / DARK TEXT CORRECTION
   ========================================================== */

/* Main application text */
.stApp,
.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stApp small,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] span,
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p,
.stApp [data-testid="stText"],
.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricValue"],
.stApp [data-testid="stMetricDelta"] {
    color: #24151D !important;
}

/* All headings */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6 {
    color: #24151D !important;
}

/* Hero and dashboard card text */
.stApp .hero h1,
.stApp .hero p,
.stApp .kid-card,
.stApp .kid-card p,
.stApp .kid-card h3,
.stApp .kid-card h4 {
    color: #24151D !important;
}

/* AI Tutor chat messages */
.stApp [data-testid="stChatMessage"],
.stApp [data-testid="stChatMessage"] *,
.stApp [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
.stApp [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] * {
    color: #24151D !important;
}

/* Text input and text area */
.stApp input,
.stApp textarea,
.stApp [data-baseweb="select"] *,
.stApp [data-testid="stChatInput"] textarea {
    color: #24151D !important;
    -webkit-text-fill-color: #24151D !important;
    caret-color: #24151D !important;
}

/* Placeholder text */
.stApp input::placeholder,
.stApp textarea::placeholder,
.stApp [data-testid="stChatInput"] textarea::placeholder {
    color: #75616B !important;
    -webkit-text-fill-color: #75616B !important;
    opacity: 1 !important;
}

/* Buttons retain white text */
.stApp div.stButton > button,
.stApp div.stButton > button *,
.stApp [data-testid="stDownloadButton"] button,
.stApp [data-testid="stDownloadButton"] button * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Sidebar retains white text */
[data-testid="stSidebar"],
[data-testid="stSidebar"] * {
    color: #FFF4F1 !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# SESSION STATE
# ==========================================================

def init_state():
    defaults = {
        "chunks": [],
        "chunk_sources": [],
        "vectorizer": None,
        "matrix": None,
        "book_name": "",
        "messages": [],
        "last_context": "",
        "language": "Simple English",
        "quiz_text": "",
        "activity_text": ""
    }

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


# ==========================================================
# OLLAMA AI RESPONSE
# ==========================================================

def ollama_reply(prompt, system=None):
    messages = []

    if system:
        messages.append({
            "role": "system",
            "content": system
        })

    messages.append({
        "role": "user",
        "content": prompt
    })

    try:
        response = ollama.chat(
            model=MODEL,
            messages=messages,
            options={"temperature": 0.5}
        )

        return response["message"]["content"].strip()

    except Exception as exc:
        return (
            f"Could not connect to Ollama. "
            f"Make sure Ollama is running and the model "
            f"`{MODEL}` is installed. Details: {exc}"
        )


# ==========================================================
# TEXTBOOK PROCESSING
# ==========================================================

def split_into_chunks(text, chunk_size=900, overlap=140):
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    pieces = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()

        if piece:
            pieces.append(piece)

        if end == len(text):
            break

        start = max(end - overlap, start + 1)

    return pieces


def add_pdf(uploaded_file):
    try:
        reader = PdfReader(uploaded_file)

        full_text = "\n".join(
            (page.extract_text() or "")
            for page in reader.pages
        )

        chunks = split_into_chunks(full_text)

        if not chunks:
            return False, (
                "No selectable text was found. "
                "This may be a scanned PDF; use an OCR version."
            )

        old = st.session_state.chunks
        old_sources = st.session_state.chunk_sources

        digest = hashlib.md5(
            uploaded_file.getvalue()
        ).hexdigest()[:10]

        # Avoid adding the same PDF twice.
        if digest in st.session_state.get("uploaded_hashes", set()):
            return False, "This textbook is already loaded."

        st.session_state.uploaded_hashes = set(
            st.session_state.get("uploaded_hashes", set())
        )

        st.session_state.uploaded_hashes.add(digest)

        st.session_state.chunks = old + chunks

        st.session_state.chunk_sources = (
            old_sources + [uploaded_file.name] * len(chunks)
        )

        st.session_state.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=25000
        )

        st.session_state.matrix = (
            st.session_state.vectorizer.fit_transform(
                st.session_state.chunks
            )
        )

        st.session_state.book_name = uploaded_file.name

        return True, (
            f"Loaded {len(reader.pages)} pages "
            f"and indexed {len(chunks)} text passages."
        )

    except Exception as exc:
        return False, f"Could not read this PDF: {exc}"


# ==========================================================
# TEXTBOOK RETRIEVAL
# ==========================================================

def retrieve(query, top_k=4):
    if (
        not st.session_state.chunks
        or st.session_state.vectorizer is None
    ):
        return []

    qv = st.session_state.vectorizer.transform([query])

    scores = cosine_similarity(
        qv,
        st.session_state.matrix
    ).flatten()

    best = scores.argsort()[::-1][:top_k]

    return [
        (
            st.session_state.chunks[i],
            st.session_state.chunk_sources[i],
            float(scores[i])
        )
        for i in best
        if scores[i] > 0
    ]


def make_context(results):
    return "\n\n".join([
        f"[Source: {src} | Match: {score:.2f}]\n{chunk}"
        for chunk, src, score in results
    ])


# ==========================================================
# YOUTUBE INTEGRATION
# ==========================================================

def youtube_search(query, max_results=6):
    if not YOUTUBE_API_KEY:
        return None

    url = "https://www.googleapis.com/youtube/v3/search"

    params = {
        "part": "snippet",
        "q": query + " for kids educational",
        "type": "video",
        "maxResults": max_results,
        "safeSearch": "strict",
        "key": YOUTUBE_API_KEY
    }

    try:
        r = requests.get(
            url,
            params=params,
            timeout=15
        )

        r.raise_for_status()

        return r.json().get("items", [])

    except Exception as exc:
        st.warning(f"YouTube search could not load: {exc}")
        return []


def show_videos(query):
    if not YOUTUBE_API_KEY:
        st.info(
            "Add your YouTube Data API key to the `.env` file "
            "to show playable video cards here. "
            "For now, use the safe YouTube search link below."
        )

        from urllib.parse import quote_plus

        st.link_button(
            "Search YouTube for this topic",
            "https://www.youtube.com/results?search_query="
            + quote_plus(query + " educational for kids")
        )

        return

    items = youtube_search(query)

    if not items:
        st.info("No videos found. Try a shorter topic phrase.")
        return

    cols = st.columns(2)

    for i, item in enumerate(items):
        vid = item["id"]["videoId"]
        snippet = item["snippet"]

        with cols[i % 2]:
            st.markdown(f"**{snippet['title']}**")

            st.video(
                f"https://www.youtube.com/watch?v={vid}"
            )

            st.caption(
                f"{snippet['channelTitle']} · "
                f"{snippet['publishedAt'][:10]}"
            )


# ==========================================================
# COMMON FUNCTIONS
# ==========================================================

def hero(title, subtitle):
    st.markdown(
        f'<div class="hero">'
        f'<h1>{title}</h1>'
        f'<p>{subtitle}</p>'
        f'</div>',
        unsafe_allow_html=True
    )


def need_book():
    if not st.session_state.chunks:
        st.warning(
            "Upload a textbook PDF first in **Textbook Library**."
        )
        return False

    return True


# ==========================================================
# SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.markdown("# 🌈 KiddoAI")
st.sidebar.caption("Learn • Explore • Imagine • Grow")

pages = [
    ("🏡", "Home Dashboard"),
    ("🧑‍🏫", "AI Tutor"),
    ("📚", "Textbook Library"),
    ("🔎", "Smart Learning"),
    ("🧩", "Quiz Centre"),
    ("🎨", "Learning Activities"),
    ("▶️", "YouTube Learning"),
    ("📊", "Progress & Reports"),
    ("⚙️", "Settings"),
]

if "current_page" not in st.session_state:
    st.session_state.current_page = "Home Dashboard"

st.sidebar.markdown("### Your learning space")

for page_icon, page_label in pages:
    selected = (
        st.session_state.current_page == page_label
    )

    button_label = f"{page_icon}   {page_label}"

    if st.sidebar.button(
        button_label,
        key=f"nav_{page_label.lower().replace(' ', '_')}",
        use_container_width=True,
        type="primary" if selected else "secondary"
    ):
        st.session_state.current_page = page_label
        st.rerun()


page = st.session_state.current_page

st.sidebar.divider()

st.sidebar.selectbox(
    "Explanation language",
    ["Simple English", "Tamil", "English + Tamil"],
    key="language"
)

st.sidebar.caption(f"Local AI model: `{MODEL}`")
st.sidebar.caption("No login required • Runs on your computer")


# ==========================================================
# HOME DASHBOARD
# ==========================================================

if page == "Home Dashboard":

    hero(
        "Welcome to KiddoAI! 🌈",
        "Your friendly learning companion — learn one little thing every day."
    )

    st.write("")

    a, b, c = st.columns(3)

    with a:
        st.markdown(
            '<div class="kid-card">'
            '<h3>📚 Textbook Library</h3>'
            '<p>Upload your PDF and explore your lessons.</p>'
            '</div>',
            unsafe_allow_html=True
        )

    with b:
        st.markdown(
            '<div class="kid-card">'
            '<h3>🧠 AI Tutor</h3>'
            '<p>Ask questions and get easy explanations.</p>'
            '</div>',
            unsafe_allow_html=True
        )

    with c:
        st.markdown(
            '<div class="kid-card">'
            '<h3>⭐ Practice</h3>'
            '<p>Try quizzes, activities and videos.</p>'
            '</div>',
            unsafe_allow_html=True
        )

    st.write("")

    x, y, z = st.columns(3)

    x.metric(
        "Text passages indexed",
        len(st.session_state.chunks)
    )

    y.metric(
        "Textbook loaded",
        "Yes" if st.session_state.chunks else "Not yet"
    )

    z.metric("AI model", MODEL)

    st.subheader("🚀 Your six-step learning workflow")

    steps = [
        ("1. Search", "Search your uploaded textbook."),
        ("2. Retrieve", "Find the most relevant paragraphs."),
        ("3. Explain", "Ask Ollama to explain them simply."),
        ("4. Quiz", "Create a quiz from the lesson."),
        ("5. Activity", "Get a hands-on learning idea."),
        ("6. Watch", "Explore related educational videos.")
    ]

    cols = st.columns(3)

    for i, (name, desc) in enumerate(steps):
        with cols[i % 3]:
            st.markdown(
                f'<div class="kid-card">'
                f'<h4>{name}</h4>'
                f'<p>{desc}</p>'
                f'</div>',
                unsafe_allow_html=True
            )

    st.info(
        "Start by opening **Textbook Library** "
        "and uploading a textbook PDF."
    )


# ==========================================================
# TEXTBOOK LIBRARY
# ==========================================================

elif page == "Textbook Library":

    hero(
        "📚 Textbook Library",
        "Bring your lesson into KiddoAI."
    )

    uploads = st.file_uploader(
        "Upload one or more textbook PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploads:
        for f in uploads:
            if st.button(
                f"Process {f.name}",
                key="process_" + f.name
            ):
                ok, msg = add_pdf(f)
                (st.success if ok else st.warning)(msg)

    st.write("")
    st.subheader("Your loaded learning material")

    if st.session_state.chunks:

        st.success(
            f"{len(st.session_state.chunks)} passages are ready for search."
        )

        st.write(
            "Latest textbook:",
            st.session_state.book_name or "Uploaded textbook"
        )

        with st.expander("Preview an indexed passage"):
            st.write(st.session_state.chunks[0][:1200])

        if st.button("Clear all uploaded textbook data"):

            for key in [
                "chunks",
                "chunk_sources",
                "vectorizer",
                "matrix",
                "book_name",
                "uploaded_hashes"
            ]:
                if key in st.session_state:
                    del st.session_state[key]

            st.rerun()

    else:
        st.caption(
            "No textbook has been indexed in this session yet."
        )


# ==========================================================
# SMART LEARNING
# ==========================================================

elif page == "Smart Learning":

    hero(
        "🔎 Smart Learning",
        "Search → Retrieve → Explain → Practise"
    )

    if need_book():

        topic = st.text_input(
            "What topic do you want to learn?",
            "Photosynthesis"
        )

        if st.button(
            "Find textbook paragraphs",
            type="primary"
        ):

            results = retrieve(topic, 5)

            st.session_state.last_context = make_context(results)
            st.session_state.smart_topic = topic
            st.session_state.smart_results = results

        results = st.session_state.get(
            "smart_results",
            []
        )

        if results:

            st.subheader(
                "Step 1–2: Relevant textbook paragraphs"
            )

            for i, (chunk, src, score) in enumerate(results, 1):

                with st.expander(
                    f"Paragraph {i} · {src} · match {score:.2f}",
                    expanded=(i == 1)
                ):
                    st.write(chunk)

            if st.button(
                "Explain this topic with KiddoAI",
                type="primary"
            ):

                lang = st.session_state.language

                prompt = f"""Topic: {st.session_state.smart_topic}
Language preference: {lang}
Retrieved textbook information:
{st.session_state.last_context}

Explain the topic to a child aged 6–12 using short sentences, simple words, one everyday example, and a friendly tone. Use the retrieved textbook information as the main source. If it does not contain enough information, say what is missing. Do not invent textbook quotations. Do not show internal reasoning."""

                st.session_state.smart_explanation = ollama_reply(
                    prompt,
                    "You are KiddoAI, a careful and friendly learning tutor for children. Be accurate, safe, encouraging and age-appropriate."
                )

            if st.session_state.get("smart_explanation"):

                st.subheader(
                    "Step 3: Child-friendly explanation"
                )

                st.write(
                    st.session_state.smart_explanation
                )

                st.caption(
                    "Grounded in the retrieved passages shown above."
                )

                if st.button(
                    "Create a quiz from this lesson"
                ):

                    st.session_state.quiz_text = ollama_reply(
                        f"Create 5 short multiple-choice questions for children about {st.session_state.smart_topic}. Use this source material:\n{st.session_state.last_context}\nGive four options A-D and show the correct answer after each question. Keep it simple. Language: {st.session_state.language}.",
                        "You create accurate educational quizzes only from the supplied source."
                    )

                    st.session_state.activity_text = ollama_reply(
                        f"Suggest one safe, low-cost, hands-on learning activity for a child about {st.session_state.smart_topic}. Include materials, 3 steps and what the child learns. Language: {st.session_state.language}.",
                        "You suggest safe, age-appropriate educational activities."
                    )

                    st.success(
                        "Quiz and activity created. "
                        "Open Quiz Centre and Learning Activities."
                    )

        elif st.session_state.get("smart_topic"):
            st.info(
                "No matching paragraph found. "
                "Try a different keyword or phrase."
            )


# ==========================================================
# AI TUTOR
# ==========================================================

elif page == "AI Tutor":

    hero(
        "🧑‍🏫 AI Tutor",
        "Ask anything you are curious about."
    )

    st.caption(
        "For textbook-based answers, upload a PDF and use Smart Learning."
    )

    for m in st.session_state.messages:

        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    prompt = st.chat_input(
        "Ask KiddoAI a question..."
    )

    if prompt:

        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                answer = ollama_reply(
                    f"Explain this to a child aged 6–12. Use {st.session_state.language}. Keep it friendly, accurate and concise. Use an example. Do not reveal internal reasoning.\n\nQuestion: {prompt}",
                    "You are KiddoAI, a safe, patient and encouraging educational tutor."
                )

            st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

    if st.button("Clear tutor conversation"):

        st.session_state.messages = []
        st.rerun()


# ==========================================================
# QUIZ CENTRE
# ==========================================================

# ==========================================================
# QUIZ CENTRE - IMPROVED VERSION
# ==========================================================

elif page == "Quiz Centre":

    hero(
        "🧩 Quiz Centre",
        "A little practice makes learning stronger!"
    )

    if "quiz_loading_error" not in st.session_state:
        st.session_state.quiz_loading_error = ""

    if st.session_state.quiz_text:
        st.markdown("### 🌟 Your Generated Quiz")
        st.markdown(st.session_state.quiz_text)

        if st.button("Make a new quiz"):
            st.session_state.quiz_text = ""
            st.rerun()

    else:
        topic = st.text_input(
            "Quiz topic",
            value=st.session_state.get(
                "smart_topic", "Solar System"
            ),
            key="quiz_topic_input"
        )

        if st.button("Generate a quiz", type="primary"):

            if not topic.strip():
                st.warning("Please enter a topic.")
            else:
                with st.spinner("KiddoAI is creating your quiz..."):
                    try:
                        source = st.session_state.last_context

                        if not source:
                            source = (
                                "Use accurate elementary-school "
                                "science knowledge."
                            )

                        prompt = f"""
Create exactly 5 multiple-choice questions
for children aged 6 to 12.

Topic: {topic}

Source material:
{source}

Requirements:
- Give four options A, B, C and D.
- Show the correct answer after each question.
- Give a short explanation.
- Use simple language.
- Use {st.session_state.language}.
- Format the questions clearly.
"""

                        result = ollama_reply(
                            prompt,
                            "You are KiddoAI, a friendly and accurate quiz creator."
                        )

                        if (
                            not result
                            or "Could not connect to Ollama" in result
                        ):
                            st.error(result or "No quiz was generated.")
                        else:
                            st.session_state.quiz_text = result
                            st.rerun()

                    except Exception as exc:
                        st.error(f"Quiz generation failed: {exc}")

# ==========================================================
# LEARNING ACTIVITIES
# ==========================================================

elif page == "Learning Activities":

    hero(
        "🎨 Learning Activities",
        "Turn a lesson into something you can do."
    )

    if st.session_state.activity_text:
        st.markdown(st.session_state.activity_text)

    topic = st.text_input(
        "What topic should the activity teach?",
        st.session_state.get(
            "smart_topic",
            "Photosynthesis"
        )
    )

    if st.button(
        "Suggest a learning activity",
        type="primary"
    ):

        st.session_state.activity_text = ollama_reply(
            f"Suggest one safe, inexpensive, age-appropriate activity for a child aged 6–12 about {topic}. Include: activity name, materials, 3 numbered steps, and what the child learns. Language: {st.session_state.language}.",
            "You design safe hands-on learning activities. Never suggest tasting unknown plants or chemicals, unsafe tools, or unsupervised outdoor activities."
        )

        st.rerun()


# ==========================================================
# YOUTUBE LEARNING
# ==========================================================

elif page == "YouTube Learning":

    hero(
        "▶️ YouTube Learning",
        "Find videos that help bring a lesson to life."
    )

    topic = st.text_input(
        "Search educational videos",
        st.session_state.get(
            "smart_topic",
            "Photosynthesis for kids"
        )
    )

    if st.button(
        "Find videos",
        type="primary"
    ):
        st.session_state.video_topic = topic

    if st.session_state.get("video_topic"):
        show_videos(st.session_state.video_topic)

    st.caption(
        "Videos are retrieved from YouTube. "
        "A YouTube Data API key is required for embedded video results."
    )


# ==========================================================
# PROGRESS AND REPORTS
# ==========================================================

elif page == "Progress & Reports":

    hero(
        "📊 Progress & Reports",
        "Your learning journey at a glance."
    )

    st.info(
        "Progress tracking is a starter dashboard. "
        "Quiz history and saved learner profiles "
        "can be added in a future version."
    )

    p1, p2, p3 = st.columns(3)

    p1.metric(
        "Textbook passages",
        len(st.session_state.chunks)
    )

    p2.metric(
        "Tutor messages",
        len(st.session_state.messages)
    )

    p3.metric(
        "Current AI model",
        MODEL
    )


# ==========================================================
# SETTINGS
# ==========================================================

elif page == "Settings":

    hero(
        "⚙️ Settings",
        "A few details to keep KiddoAI running smoothly."
    )

    st.write("**Ollama model:**", MODEL)

    st.write(
        "**Ollama service:**",
        "Usually available at `http://localhost:11434`."
    )

    st.write(
        "**YouTube integration:**",
        "Configured" if YOUTUBE_API_KEY
        else "API key not added yet"
    )

    st.markdown("### Quick checks")

    st.code(
        "ollama list\n"
        "ollama run qwen3:0.6b\n"
        "python -m streamlit run app.py",
        language="powershell"
    )

    st.markdown("### YouTube setup")

    st.write(
        "Create a YouTube Data API v3 key in Google Cloud Console, "
        "then put it in `.env` as "
        "`YOUTUBE_API_KEY=your_key`. Restart the app."
    )

    st.markdown("### Privacy")

    st.write(
        "Textbook processing and Ollama answers run locally "
        "on your computer. YouTube search sends the topic "
        "to YouTube when you use that feature."
    )
