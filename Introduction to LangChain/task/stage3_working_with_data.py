# =========================================================
# Vector Search for Planetary Information with Chroma
#
# This script loads planetary descriptions from text files,
# generates embeddings, stores them in a Chroma vector store,
# and retrieves the most relevant document for user queries.
# =========================================================

# Install required packages:
# pip install langchain-community langchain-openai langchain-chroma chromadb python-dotenv

import os
import dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma



# ---------------------------------------------------------
# 1. Load environment variables (API key in .env)
# ---------------------------------------------------------
dotenv.load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAIAPIKEY")

# ---------------------------------------------------------
# 2. Load all planet descriptions from the 'planets/' folder
# ---------------------------------------------------------
loader = DirectoryLoader("planets", glob="*.txt", loader_cls=TextLoader)
documents = loader.load()
print(f"Loaded {len(documents)} documents from 'planets/'")

# ---------------------------------------------------------
# 3. Split text into manageable chunks
# ---------------------------------------------------------
# This prevents errors with long documents and ensures embeddings
# are created on smaller pieces of text.
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)
print(f"Split into {len(docs)} text chunks.")

# ---------------------------------------------------------
# 4. Initialize embeddings model
# ---------------------------------------------------------
embedding_model = OpenAIEmbeddings(
    model="text-embedding-ada-002",
    api_key=OPENAI_API_KEY
)

# ---------------------------------------------------------
# 5. Create Chroma vector store
# ---------------------------------------------------------
db = Chroma.from_documents(docs, embedding_model)
print("Chroma vector store created successfully.")

# ---------------------------------------------------------
# 6. Interactive query loop
# ---------------------------------------------------------
print("\nAsk me about the planets! (type 'exit' to quit)\n")

while True:
    query = input("> ")
    if query.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    results = db.similarity_search(query, k=1)
    if results:
        print("\n--- Retrieved Document ---")
        print(results[0].page_content)
        print("--------------------------\n")
    else:
        print("No relevant information found.\n")

