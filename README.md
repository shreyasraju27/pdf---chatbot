# 📄 AI PDF Chatbot (RAG)

Upload one or more PDFs and chat with them using Retrieval-Augmented Generation (RAG). Ask questions in natural language and get answers grounded in your document content, complete with source citations (file name + page number).

**🔗 Live demo:** [pdf---chatbot-5xvk5kaeeiekqv4j3xv4wg.streamlit.app](https://pdf---chatbot-5xvk5kaeeiekqv4j3xv4wg.streamlit.app)

## How it works

1. **Upload** — PDFs are uploaded through the sidebar and parsed page by page.
2. **Chunk** — Text is split into overlapping chunks for better retrieval accuracy.
3. **Embed** — Each chunk is converted into a vector embedding using Google's Gemini embedding model.
4. **Store** — Embeddings are stored in a ChromaDB vector database, scoped to a unique session ID per user so different visitors' documents never mix.
5. **Retrieve & Generate** — When a question is asked, the most relevant chunks are retrieved and passed to Gemini along with the question to generate a grounded answer.

## Tech stack

- **LangChain** — orchestration of the RAG pipeline
- **Google Gemini** — embeddings (`gemini-embedding-001`) and chat generation (`gemini-flash-latest`)
- **ChromaDB** — vector store for semantic search
- **Streamlit** — web interface
- **PyPDF** — PDF text extraction

## Running locally

\`\`\`bash
git clone https://github.com/shreyasraju27/pdf---chatbot.git
cd pdf---chatbot
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # macOS/Linux

pip install -r requirements.txt
\`\`\`

Create a `.env` file in the project root:

\`\`\`
GOOGLE_API_KEY=your_gemini_api_key
\`\`\`

Get a free key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

Then run:

\`\`\`bash
streamlit run app.py
\`\`\`

## Notes

- Each browser session gets its own isolated vector store, so multiple people can use the app at the same time without seeing each other's document content.
- Uses Google Gemini's free tier — no billing required to run this project.