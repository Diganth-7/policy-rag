
import os
import streamlit as st
import fitz
import numpy as np



from google import genai
from google.genai import types
from dotenv import load_dotenv
# ==================================
# CONFIGURATION
# ==================================

load_dotenv()

st.set_page_config(
    page_title="Policy Q&A",
    page_icon="📄",
    layout="wide"
)

st.markdown("""
<style>
    .stApp {
        background: #0B1120;
        color: #E5E7EB;
    }
    [data-testid="stSidebar"] {
        background: #111827;
        border-right: 1px solid #263449;
    }
    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
    }
    h1 {
        color: #F8FAFC !important;
        font-weight: 750 !important;
        letter-spacing: -1px;
    }
    h2, h3 { color: #E2E8F0 !important; }
    .stButton > button {
        background: #2563EB;
        color: white;
        border: 0;
        border-radius: 10px;
        font-weight: 600;
        min-height: 42px;
    }
    .stButton > button:hover {
        background: #1D4ED8;
        color: white;
    }
    [data-testid="stChatInput"] {
        border: 1px solid #334155;
        border-radius: 14px;
    }
    [data-testid="stExpander"] {
        background: #111827;
        border: 1px solid #263449;
        border-radius: 12px;
    }
    [data-testid="stFileUploader"] {
        background: #172033;
        border-radius: 12px;
        padding: 10px;
    }
    [data-testid="stAlert"] { border-radius: 10px; }
    hr { border-color: #263449; }
</style>
""", unsafe_allow_html=True)

st.title("Document Intelligence")
st.caption("Your AI-powered workspace for exploring policy documents.")
st.divider()

col1, col2 = st.columns(2)
with col1:
    st.markdown("**DOCUMENT SEARCH**")
    st.caption("Find information across your uploaded PDFs.")
with col2:
    st.markdown("**SOURCE-GROUNDED ANSWERS**")
    st.caption("Every response comes with supporting passages.")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
THRESHOLD = float(os.getenv("RAG_THRESHOLD", "0.30"))

if not API_KEY:
    st.error("Gemini API key missing in .env")
    st.stop()

client = genai.Client(api_key=API_KEY)


# ==================================
# LOAD LOCAL EMBEDDING MODEL
# ==================================




# ==================================
# PDF EXTRACTION
# ==================================

def extract_pdf(pdf):

    document = fitz.open(
        stream=pdf.getvalue(),
        filetype="pdf"
    )

    pages = []

    for number, page in enumerate(document):

        text = page.get_text()

        if text.strip():
            pages.append({
                "filename": pdf.name,
                "page": number + 1,
                "text": text
            })

    return pages


# ==================================
# TOKEN-BASED CHUNKING
# ==================================


def create_chunks(pages, chunk_size=350, overlap=55):

    chunks = []

    for page in pages:

        words = page["text"].split()

        step = chunk_size - overlap

        for start in range(0, len(words), step):

            chunk_text = " ".join(
                words[start:start + chunk_size]
            )

            if chunk_text.strip():

                chunks.append({
                    "text": chunk_text,
                    "page": page["page"],
                    "filename": page["filename"]
                })

    return chunks



# ==================================
# GENERATE EMBEDDINGS + FAISS INDEX
# ==================================
def generate_embeddings(texts, task_type):

    all_embeddings = []

    # Process in batches
    for i in range(0, len(texts), 50):

        batch = texts[i:i + 50]

        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type
            )
        )

        for embedding in response.embeddings:
            all_embeddings.append(embedding.values)

    vectors = np.asarray(
        all_embeddings,
        dtype="float32"
    )

    # Normalize vectors for cosine similarity
    faiss_free_vectors = vectors / np.maximum(
        np.linalg.norm(vectors, axis=1, keepdims=True),
        1e-12
    )

    return faiss_free_vectors


def create_index(chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(
        texts,
        "RETRIEVAL_DOCUMENT"
    )

    return embeddings



# ==================================
# RETRIEVAL
# ==================================



def retrieve(question, index, chunks):

    query_embeddings = generate_embeddings(
        [question],
        "RETRIEVAL_QUERY"
    )

    scores = np.dot(
        index,
        query_embeddings[0]
    )

    top_ids = np.argsort(scores)[::-1][:3]

    results = []

    for idx in top_ids:

        results.append({
            "score": float(scores[idx]),
            "chunk": chunks[idx]
        })

    return results




# ==================================
# GROUNDED ANSWER GENERATION
# ==================================

def generate_answer(question, results):

    if not results:
        return None

    if results[0]["score"] < THRESHOLD:
        return None

    context = ""

    for i, result in enumerate(results):

        chunk = result["chunk"]

        context += f"""
SOURCE {i+1}
Document: {chunk['filename']}
Page: {chunk['page']}
Passage:
{chunk['text']}

"""

    prompt = f"""
You are a strict document question-answering assistant.

Answer the question using ONLY the source passages.

RULES:
1. Never use external knowledge.
2. Never invent missing information.
3. If the answer is not directly supported,
   respond exactly: NOT FOUND IN DOCUMENT.
4. Give a concise answer.
5. Cite supporting sources using [SOURCE 1],
   [SOURCE 2], etc.
6. Do not make assumptions.

SOURCE PASSAGES:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    answer = response.text.strip()

    if "NOT FOUND IN DOCUMENT" in answer.upper():
        return None

    return answer


# ==================================
# FRONTEND
# ==================================

st.sidebar.title("Document Workspace")
st.sidebar.caption("Manage your knowledge base")
st.sidebar.divider()
st.sidebar.markdown("### Upload documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload policy PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

if st.sidebar.button(
    "Process Documents",
    disabled=not uploaded_files
):

    with st.spinner("Extracting and indexing documents..."):

        pages = []

        for pdf in uploaded_files:
            pages.extend(extract_pdf(pdf))

        chunks = create_chunks(pages)

        if not chunks:
            st.error("No readable text found in PDFs.")
            st.stop()

        index = create_index(chunks)

        st.session_state.index = index
        st.session_state.chunks = chunks
        st.session_state.history = []

        st.session_state.document_names = [
            pdf.name for pdf in uploaded_files
        ]

    st.success(
        f"{len(uploaded_files)} PDFs processed "
        f"into {len(chunks)} chunks."
    )


# ==================================
# CHAT INTERFACE
# ==================================

if "index" in st.session_state:

    st.subheader("Ask your documents")
    st.caption("Ask questions in natural language. I'll find the relevant passages.")

    question = st.chat_input(
        "Ask something about your documents..."
    )

    if question:

        with st.spinner("Searching documents..."):

            results = retrieve(
                question,
                st.session_state.index,
                st.session_state.chunks
            )

            error = None

            try:
                 answer = generate_answer(question, results)

            except Exception as e:
                 answer = None
                 error = str(e)

            st.session_state.history.append({
                "question": question,
                "answer": answer,
                "error": error,
                "results": results
})

    for item in reversed(st.session_state.history):

        with st.container(border=True):

            st.markdown("**Question:**")
            st.write(item["question"])

            if item.get("error"):

                 st.error(f"Generation failed: {item['error']}")

            elif item["answer"] is None:

                 st.warning("Not found in document.")

            else:

                 st.markdown("#### Answer")
                 st.markdown(item["answer"])

            with st.expander("View source passages"):

                if not item["results"]:
                    st.write("No relevant passages retrieved.")

                for i, result in enumerate(item["results"]):

                    chunk = result["chunk"]

                    st.markdown(
                        f"**SOURCE {i+1}: "
                        f"{chunk['filename']} | "
                        f"Page {chunk['page']}**"
                    )

                    st.caption(
                        f"Similarity: {result['score']:.3f}"
                    )

                    st.write(chunk["text"])
                    st.divider()

else:

    st.info("Upload PDFs and click Process Documents.")



