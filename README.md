# 🤖 Knowledge-Sync-Bot

An intelligent Customer Support Chatbot built using **Retrieval-Augmented Generation (RAG)** and **Google Gemini 1.5 Flash**. This agent provides factual answers to product questions by "syncing" its knowledge with internal company documentation.

## 🌟 Key Features
- **Contextual Accuracy:** Uses LangChain to search internal documents (PDFs/TXTs) before generating a response, preventing AI hallucinations.
- **Source Transparency:** Every response includes a "Sources" section showing exactly which part of the documentation was used.
- **Fast Performance:** Powered by the `gemini-1.5-flash` model for quick and efficient processing.

## 🛠️ Technical Stack
- **LLM:** Google Gemini 1.5 Flash
- **Orchestration:** LangChain
- **UI:** Streamlit
- **Vector Store:** InMemoryVectorStore with Pickle persistence
- **Embeddings:** Google Generative AI Embeddings (`models/embedding-001`)

---

## 🚀 Setup Instructions

Follow these steps to get the project running locally:

### 1. Clone the Repository
```bash
git clone https://github.com/Numan-Ahmad-Gohar/Knowledge-Sync-Bot.git
cd Knowledge-Sync-Bot
2. Configure Your Environment
Create a file named .env in the root directory and add your API key:

Plaintext
GEMINI_API_KEY=your_actual_api_key_here
Note: Never share your .env file or upload it to GitHub.

3. Install Dependencies
It is recommended to use a virtual environment:

Bash
# Create venv
python -m venv venv
# Activate venv (Windows)
.\venv\Scripts\activate
# Install requirements
pip install -r requirements.txt
4. Ingest Data
Place your company documents (like company_info.txt or product PDFs) inside the data/ folder, then run the ingestion script:

Bash
python ingest.py
5. Launch the Chatbot
Start the Streamlit interface:

Bash
streamlit run app.py