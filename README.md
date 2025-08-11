# 🎥 YouTube Chatbot with LangChain

This project is an AI-powered chatbot that can **summarize YouTube videos** and answer **follow-up questions** about their content.  
It uses **LangChain**, **HuggingFace LLMs**, and **FAISS** for semantic search over video transcripts.

---

## 🚀 Features
- 📄 **Fetch YouTube Transcripts**: Automatically retrieve transcripts from videos.
- 🧠 **Semantic Search**: Store transcript chunks in FAISS for efficient retrieval.
- 💬 **Interactive Q&A**: Ask questions about the video and get context-aware answers.
- 🔍 **Follow-up Questions**: The chatbot remembers previous context for deeper conversations.
- ⚡ **Local LLM Support**: Works with HuggingFace models like LLaMA.

---

## 🛠️ Tech Stack
- **LangChain** – Orchestration framework for LLMs.
- **FAISS** – Vector database for fast semantic search.
- **HuggingFace Transformers** – Local or hosted LLMs.
- **YouTube Transcript API** – To fetch video transcripts.
- **Python** – Core programming language.

---

## 📦 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/youtube-chatbot.git
   cd youtube-chatbot
