# 📄 PaperReview — AI Pre-Submission Paper Review System

An intelligent **pre-submission research paper review system** that leverages
**Retrieval-Augmented Generation (RAG)** to analyse research papers and provide
structured peer-review feedback powered by **Groq's ultra-fast LLaMA 3.3 70B** —
completely **free to use** with Groq's free tier.

---

## ✨ Features

| Feature | Details |
|---------|---------|
| **PDF Ingestion** | Extracts text from any text-based PDF using PyMuPDF |
| **Section Detection** | Regex-based parser identifies Abstract, Introduction, Methodology, Results, Conclusion, References, etc. |
| **RAG Pipeline** | TF-IDF vectorisation + cosine similarity retrieval — no heavy ML dependencies |
| **LLaMA 3.3 70B Review** | Groq runs LLaMA-3.3-70b-versatile at ~280 tokens/sec for near-instant reviews |
| **Structured Review** | JSON-structured output with per-section scores, strengths, weaknesses, suggestions |
| **Submission Checklist** | 10-item checklist covering all key review criteria |
| **Revision Categories** | Critical Issues / Major Revisions / Minor Revisions |
| **Quality Metrics** | Writing quality score + Technical soundness score |
| **Auto Fallback** | Falls back to `llama-3.1-8b-instant` automatically if rate limit is hit |
| **Export** | Download review as JSON, plain text, or print to PDF |

---

## 🏗 Architecture

```
paper_review_system/
├── backend/
│   ├── main.py                  # FastAPI server (API + static file serving)
│   ├── requirements.txt
│   ├── .env.example
│   └── services/
│       ├── pdf_service.py       # PDF extraction & section detection
│       ├── rag_service.py       # TF-IDF RAG (chunking, embedding, retrieval)
│       └── review_service.py    # Groq API + LLaMA inference
├── frontend/
│   └── index.html               # Single-file frontend (HTML + CSS + JS)
├── README.md
├── run.sh                       # Linux/Mac start script
└── run.bat                      # Windows start script
```

### RAG Pipeline

```
PDF Upload
    │
    ▼
Text Extraction (PyMuPDF)
    │
    ▼
Section Detection (Regex patterns for 8 standard sections)
    │
    ▼
TF-IDF Chunking & Vectorisation (sklearn, in-memory)
    │
    ▼
Multi-query Retrieval (5 review-focused queries)
    │
    ▼
Groq API — LLaMA-3.3-70b-versatile (ultra-fast inference)
    │
    ▼
Structured JSON Review (scores, sections, checklist, recommendations)
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- A **free** [Groq API key](https://console.groq.com) — no credit card required

### 1. Get a free Groq API key

1. Go to **https://console.groq.com**
2. Sign up / log in
3. Click **"API Keys"** in the left sidebar
4. Click **"Create API Key"** and copy it

### 2. Install dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 3. Set your API key

```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your key
GROQ_API_KEY=gsk_...
```

### 4. Start the server

**Linux / Mac:**
```bash
# From the project root
./run.sh
```

**Windows:**
```bat
run.bat
```

**Manual:**
```bash
cd backend
python main.py
```

### 5. Open the app

Navigate to **http://localhost:8000** in your browser.

---

## 🔧 Configuration

All settings are in `backend/.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *(required)* | Your Groq API key (free at console.groq.com) |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model to use |
| `PORT` | `8000` | Server port |
| `MAX_PDF_SIZE_MB` | `20` | Maximum uploaded PDF size |
| `DEBUG` | `false` | Enable hot-reload for development |

### Available Free Models

| Model | Speed | Quality | Best For |
|-------|-------|---------|----------|
| `llama-3.3-70b-versatile` | Fast | ⭐⭐⭐⭐⭐ | Best reviews (recommended) |
| `llama-3.1-8b-instant` | Fastest | ⭐⭐⭐ | Quick drafts, fallback |
| `mixtral-8x7b-32768` | Fast | ⭐⭐⭐⭐ | Long papers |

---

## 📋 API Reference

### `POST /api/review`

Upload a PDF and receive a structured review.

**Request:** `multipart/form-data` with field `file` (PDF)

**Response:**
```json
{
  "success": true,
  "paper_id": "md5hash",
  "paper_metadata": {
    "title": "...",
    "word_count": 6420,
    "estimated_pages": 16,
    "reference_count": 42,
    "figure_count": 7,
    "table_count": 3
  },
  "pdf_info": {
    "filename": "paper.pdf",
    "page_count": 12,
    "file_size_kb": 485.2,
    "sections_detected": ["abstract", "introduction", "methodology", "results", "conclusion"]
  },
  "review": {
    "overall_score": 7,
    "review_summary": "...",
    "recommendation": "Minor Revision",
    "sections": { "..." },
    "critical_issues": ["..."],
    "major_revisions": ["..."],
    "minor_revisions": ["..."],
    "checklist": { "..." },
    "web_search_findings": ["..."],
    "..."
  }
}
```

### `GET /api/health`

Check server status and API key configuration.

```json
{
  "status": "ok",
  "api_key_configured": true,
  "model": "llama-3.3-70b-versatile",
  "max_pdf_size_mb": 20,
  "provider": "Groq (Free Tier)"
}
```

---

## ⚠️ Limitations & Edge Cases

| Case | Behaviour |
|------|-----------|
| Scanned PDF (image-only) | Returns `422` with message to use a text-based PDF |
| PDF > 20 MB | Returns `413` with size information |
| Corrupted PDF | Returns `400` with error details |
| Missing API key | Returns `500` with setup instructions |
| Rate limit hit (70b) | Automatically retries with `llama-3.1-8b-instant` |
| No sections detected | Falls back to full-text analysis |
| Very large paper | Content is truncated to 12,000 chars with section prioritisation |
| No internet needed | Groq uses model knowledge — no live web search required |

---

## 🆚 Why Groq?

| | Groq (this version) | Anthropic Claude | OpenAI GPT-4 |
|---|---|---|---|
| **Cost** | ✅ Free tier | ❌ Paid only | ❌ Paid only |
| **Speed** | ✅ ~280 tok/sec | ⚠️ ~60 tok/sec | ⚠️ ~40 tok/sec |
| **Setup** | ✅ Just an API key | ❌ Billing required | ❌ Billing required |
| **Model** | LLaMA 3.3 70B | Claude Sonnet | GPT-4o |

---

## 🔒 Privacy

- PDFs are **not stored to disk** — processing is entirely in-memory
- RAG index is stored **in-memory per server session** only
- No data is logged beyond basic request metadata
- Groq's free tier data handling: see [Groq Privacy Policy](https://groq.com/privacy-policy/)

---

## 🛠 Development

```bash
# Run with hot-reload
cd backend
DEBUG=true python main.py
```

---

## 📄 License

MIT License — free for academic and commercial use.
