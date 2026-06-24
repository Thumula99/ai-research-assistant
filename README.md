# LangGraph RAG Research Assistant

This is a free-first multi-agent AI research assistant for computer science papers.

It now includes:

1. LangGraph multi-agent workflow
2. ChromaDB local vector database
3. RAG follow-up question answering
4. Citation chunks from abstracts and optional PDF pages
5. Critic loop: if summaries are weak, run summarization again once
6. Simple RAG evaluation
7. Optional RAGAS template

## Main workflow

```text
START
  → planner
  → search
  → summarize
  → critic
  → improve_summaries if critic says Weak
  → compare
  → index_chunks in ChromaDB
  → report
  → END
```

## Tech stack

- Python
- Streamlit
- LangGraph
- Gemini API
- arXiv API
- ChromaDB
- SentenceTransformers
- PyMuPDF
- pandas

## Setup

### 1. Create virtual environment

```bash
python -m venv venv
```

### 2. Activate it

Windows:

```bash
.\venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

### 3. Install packages

```bash
python -m pip install -r requirements.txt
```

### 4. Create `.env`

Copy `.env.example` and rename it to `.env`.

Add your Gemini API key:

```env
GEMINI_API_KEY=your_real_key_here
GEMINI_MODEL=gemini-2.0-flash
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

### 5. Run app

```bash
python -m streamlit run app.py
```

## First test

Topic:

```text
retrieval augmented generation evaluation
```

Recommended settings:

```text
Number of papers = 3
Use PDF text = off
```

Then ask a follow-up question:

```text
Which paper has the clearest evaluation method?
```

## Notes

- First run may take time because SentenceTransformers downloads the embedding model.
- ChromaDB stores local vector data in `data/chroma/`.
- Keep `.env` out of GitHub.
- Use PDF mode after the normal abstract mode works.

## Optional RAGAS evaluation

Install optional evaluation packages only after the main app works:

```bash
python -m pip install -r requirements-eval.txt
```

Then check `evaluation/ragas_eval_template.py`.
