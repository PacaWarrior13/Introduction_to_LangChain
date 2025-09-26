# Install the required package:
# pip install langchain-community
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
import tiktoken
import os
from langchain_openai import OpenAIEmbeddings
import dotenv
from langchain_chroma import Chroma
#env file: C:\Users\autom\PycharmProjects\Introduction to LangChain\Introduction to LangChain\task\.env

#---------------------------------------------------------------------
# Load planetary data from a text file
# loader = TextLoader("planets/mars.txt")
# documents = loader.load()
# print("Loaded documents:", documents)


#Load all text files from the 'planets_data'/ directory
# loader = DirectoryLoader("planets", glob="*.txt", loader_cls= TextLoader)
# documents = loader.load()

#---------------------------------------------------------------------
#Example using the CharacterTextSplitter using a token-based approach.
    #use the document loader to load the content of planets.txt
loader = TextLoader("planets/earth.txt")
documents = loader.load()
# #Assume the file contains a single document
# planet_text = documents[0].page_content
# #Create a text splitter using the TikToken encoder.
# #This configuration sets a chunk size of 50 tokens with no overlap.
# text_splitter = CharacterTextSplitter.from_tiktoken_encoder(
#     encoding_name="cl100k_base", chunk_size=50, chunk_overlap=0
# )
# #split the document text into chunks
# texts = text_splitter.split_text(planet_text)
# print(texts[0]) #The text file is short so no difference in output.

#---------------------------------------------------------------------
#VECTOR STORES

dotenv.load_dotenv()
#Initialize OpenAI embeddings
embedding_model = OpenAIEmbeddings(
    model="text-embedding-ada-002",
    api_key=os.getenv("OPENAIAPIKEY")
)

#Create a Chroma vector store from the loaded documents and embeddings.
db = Chroma.from_documents(documents, embedding_model)

#Perform a similarity search on the vector store with a sample query.
query = "What makes Saturn unique?"
docs = db.similarity_search(query)

#print the content of the most similar document.
print(docs[0].page_content)
