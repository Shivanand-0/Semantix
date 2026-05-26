# 🔍 Semantic Similarity Search Engine

# live link: https://semantix.streamlit.app/

A natural language search application that retrieves documents based on their **meaning and context** rather than exact keyword matches. This project demonstrates how to build a locally-run or cloud-deployed Retrieval-Augmented Generation (RAG) style vector database pipeline.

## ✨ Features

* **Semantic Search:** Uses Hugging Face embeddings to understand the context of your queries.
* **Vector Database:** Leverages ChromaDB to store and query document embeddings efficiently.
* **Interactive UI:** A clean, user-friendly interface built with Streamlit.
* **Dynamic Knowledge Base:** Add your own custom documents directly through the web interface to see how the search adapts in real-time.
* **Adjustable Results:** Tweak the "Top K" slider to return more or fewer document matches.

## 🛠️ Tech Stack

* **Frontend / UI:** [Streamlit](https://streamlit.io/)
* **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2` model via Hugging Face)
* **Vector Database:** [ChromaDB](https://www.trychroma.com/) (running in-memory)

## 🚀 Local Setup & Installation

### Prerequisites
**Important:** Please ensure you are using **Python 3.11 or 3.12**. Python 3.14 currently has known incompatibilities with the underlying `protobuf` dependencies used by Streamlit and ChromaDB.

### 1. Clone the repository
```bash
git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
cd YOUR_REPO_NAME
