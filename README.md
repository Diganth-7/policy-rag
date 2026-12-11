# Policy Q&A – Citation-Grounded PDF RAG System

A document question-answering application built using Retrieval-Augmented Generation (RAG). Users can upload policy PDF documents and ask questions about their contents. The system retrieves relevant passages and generates answers grounded in the uploaded documents, with source references.

## Features

- Upload multiple PDF documents.
- Extract text and page numbers using PyMuPDF.
- Divide extracted text into overlapping chunks.
- Generate document and query embeddings using Google's Gemini Embedding API.
- Retrieve relevant passages using cosine similarity.
- Generate answers using the Gemini API.
- Display retrieved source passages with document names and page numbers.
- Avoid unsupported answers by instructing the model to respond when information is not found in the documents.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| PyMuPDF | PDF text extraction |
| NumPy | Vector operations and similarity calculations |
| Google Gemini API | Embeddings and answer generation |
| python-dotenv | Environment variable management |

## System Architecture

The application follows a basic RAG pipeline:

1. **PDF Upload:** Users upload one or more policy PDF documents.
2. **Text Extraction:** PyMuPDF extracts text from each page while preserving document names and page numbers.
3. **Text Chunking:** Extracted text is divided into chunks of approximately 350 words with an overlap of 55 words.
4. **Embedding Generation:** Gemini generates vector embeddings for the document chunks.
5. **Similarity Search:** The user's question is converted into an embedding. NumPy calculates cosine similarity to identify the three most relevant chunks.
6. **Answer Generation:** The retrieved passages are supplied to Gemini as context.
7. **Source Display:** The application displays the generated answer and the retrieved passages with their document names and page numbers.

## Project Structure

```text
policy-rag/
│
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── .env.example        # Example environment configuration
├── .gitignore          # Files excluded from Git
└── README.md           # Project documentation
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Diganth-7/policy-rag.git
cd policy-rag
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root directory.

Add your Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```

Obtain an API key through Google AI Studio:

https://aistudio.google.com/apikey

Never upload your actual `.env` file or API key to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Engineering Decisions

### 1. Gemini Embeddings Instead of Local Embedding Models

The project initially considered local embedding models, but dependency and compatibility issues in the Windows environment made that approach unsuitable.

Gemini's embedding API was selected to generate document and query embeddings without requiring a locally installed machine-learning model.

### 2. NumPy Instead of FAISS

NumPy was selected to perform vector similarity calculations.

The application normalizes the embedding vectors and uses dot products to calculate cosine similarity.

This avoids additional native-library dependencies and keeps the implementation relatively simple.

### 3. Chunking with Overlap

Documents are divided into chunks of 350 words with 55 words of overlap.

Overlap helps preserve context when information spans adjacent chunks.

### 4. Top-3 Retrieval

The application retrieves the three chunks with the highest similarity scores.

This limits the amount of context passed to the language model while retaining multiple relevant passages.

### 5. Grounded Answer Generation

The generation prompt instructs Gemini to:
- Use only the retrieved document passages.
- Avoid external knowledge and unsupported assumptions.
- Respond with `NOT FOUND IN DOCUMENT` when the answer is unsupported.
- Include source references in its answer.

## Security Considerations

- API keys are stored in environment variables using `.env`.
- `.env` is included in `.gitignore`.
- `.env.example` contains only a placeholder API key.
- API credentials are not hardcoded into the application.
- Uploaded PDF documents and virtual environments are excluded from Git tracking.

## Current Limitations

- The application currently processes text-based PDFs; scanned PDFs may require OCR.
- Embeddings are generated through an external API, requiring an internet connection.
- The application uses in-memory retrieval rather than persistent vector storage.
- Only the three highest-scoring chunks are retrieved.
- Retrieval quality depends on document structure, chunking and the similarity threshold.
- The application does not provide authentication or multi-user access controls.

## Future Improvements

- Add OCR support for scanned PDF documents.
- Introduce persistent vector storage.
- Improve retrieval using hybrid keyword and semantic search.
- Add document-level filtering.
- Implement automated evaluation of retrieval accuracy and answer faithfulness.
- Add authentication and access control.

## Author

**Diganth G**

GitHub: https://github.com/Diganth-7
