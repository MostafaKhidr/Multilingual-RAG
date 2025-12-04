# RAG FastAPI System

A production-ready Retrieval-Augmented Generation (RAG) API with multilingual support, caching, and TTS capabilities.

## Prerequisites

- Python 3.11+
- Redis (for L2 caching)
- FAISS index (generated from notebook)

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

First, run the EDA notebook to download and prepare the dataset:

1. Open `notebooks/simpleEda.ipynb`
2. Run all cells to download the Natural Questions dataset to `data/`

### 3. Generate FAISS Index

After downloading the data, generate the FAISS vector index:

1. Open `notebooks/multilingual_rag.ipynb`
2. Run all cells to:
   - Load and process the dataset
   - Generate embeddings
   - Create and save the FAISS index to `../faiss_index/`

> ⚠️ **Important**: The API will not work without a pre-built FAISS index!

### 3. Configure Environment

Create a `.env` file in the parent directory with:

```env
GROQ_API_KEY=your_groq_api_key
COHERE_API_KEY=your_cohere_api_key
ELEVENLABS_API_KEY=your_elevenlabs_api_key  # Optional, for TTS
```

### 4. Start Redis (Required for L2 Cache)

```bash
redis-server
```

### 5. Run the Server

```bash
python run.py
```

Server will start at: `http://localhost:8000`

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root info |
| `/health` | GET | Health check |
| `/ask-question` | POST | Submit a question |
| `/evaluate` | POST | Get evaluation metrics |
| `/docs` | GET | Swagger UI |

## Testing

```bash
python test_api.py
```

## Project Structure

```
Multilingual RAG/
├── notebooks/
│   └── multilingual_rag.ipynb  # Run this first to generate FAISS index
│   └── simpleEda.ipynb         # Run this first to download dataset
├── data/                        # Dataset  
├── faiss_index/                 # Generated vector index
├── rag-fastapi/
│   ├── app/
│   │   ├── api/routes/          # API endpoints
│   │   ├── core/                # RAG workflow, caching, LLM
│   │   ├── db/                  # Database models
│   │   └── services/            # Business logic
│   ├── storage/                 # Database & audio files
│   └── run.py                   # Entry point
└── .env                         # API keys
└── requirements.txt             # Dependencies
```
