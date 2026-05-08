# 📄 AI Document Analyser

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.2-orange?style=flat-square)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.4-blueviolet?style=flat-square)
![Groq](https://img.shields.io/badge/Groq-Llama3.1-brightgreen?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-ff4b4b?style=flat-square&logo=streamlit)
![Deploy](https://img.shields.io/badge/Deployed-Streamlit_Cloud-ff4b4b?style=flat-square)

A **multi-document AI question answering system** that accepts multiple PDF uploads, processes them dynamically at runtime and answers questions with precise source citations — including PDF filename and page number.

🌐 **Live Demo:** [ai-document-analyser-3v98v88z6kijemxcmns92y.streamlit.app](https://ai-document-analyser-3v98v88z6kijemxcmns92y.streamlit.app/)

---

## 🔍 How It Works

```
User uploads multiple PDFs
          │
          ▼
PDFs processed & split into chunks    ← PyPDF + RecursiveCharacterTextSplitter
          │
          ▼
Chunks embedded & stored in ChromaDB  ← HuggingFace all-MiniLM-L6-v2
          │
          ▼
User asks a question
          │
          ▼
ChromaDB retrieves top 6 relevant chunks
          │
          ▼
Groq generates answer with citations   ← "Source: filename.pdf, Page 4"
          │
          ▼
Answer displayed in chat UI
```

---

## ✨ Features

- **Multi-PDF upload** — upload any number of PDFs simultaneously
- **Dynamic ingestion** — PDFs processed at runtime, no pre-ingestion required
- **Source citations** — every answer references exact PDF filename and page number
- **In-memory vector store** — ChromaDB rebuilds per session, enabling flexible document querying
- **Out-of-context handling** — clearly states when answer is not found in documents
- **Chat interface** — full conversation history maintained per session
- **Clear & reload** — reset documents and start fresh anytime

---

## 🆚 Static vs Dynamic RAG

| | Traditional RAG | This Project |
|---|---|---|
| Data ingestion | Pre-ingested, fixed | Dynamic at runtime |
| Knowledge base | Constant, pre-loaded | Changes every session |
| Use case | Known, fixed datasets | Any unknown documents |
| ChromaDB | Persistent on disk | In-memory per session |
| Flexibility | Low | High |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Document Loading | PyPDF + LangChain PyPDFLoader |
| Text Splitting | RecursiveCharacterTextSplitter |
| Embeddings | HuggingFace all-MiniLM-L6-v2 |
| Vector Store | ChromaDB (in-memory) |
| LLM | Groq (Llama 3.1 8B) via LangChain |
| Orchestration | LangChain LCEL (pipe syntax) |
| Frontend | Streamlit |
| Deployment | Streamlit Cloud |

---

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/sachmundassery/ai-document-analyser.git
cd ai-document-analyser

# Create virtual environment
python -m venv venv
source venv/Scripts/activate  # Windows Git Bash

# Install dependencies
pip install -r requirements.txt
```

Create `.env` file:
```env
GROQ_API_KEY=your_groq_key_here
```

Run the app:
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
ai-document-analyser/
│
├── app.py           ← Streamlit UI + RAG pipeline
├── data/            ← Sample PDFs for testing
├── requirements.txt
├── .env
└── .gitignore
```

---

## 💡 Key Design Decisions

**Why dynamic ingestion over pre-ingestion?**  
Pre-ingested systems require knowing the documents upfront. Dynamic ingestion processes any PDF at runtime — making the system flexible for real-world use cases where documents change frequently.

**Why in-memory ChromaDB?**  
Since documents change every session, persisting to disk would accumulate stale data. In-memory stores rebuild cleanly each session — stateless and reliable.

**Why page-level citation?**  
Answers without citations can't be verified. Page-level citations let users go directly to the source — essential for research, legal and academic use cases.

---

## 🧑‍💻 Author

**Sachin Mundassery**  
[![GitHub](https://img.shields.io/badge/GitHub-sachmundassery-black?style=flat-square&logo=github)](https://github.com/sachmundassery)

---

## 📄 License

MIT License