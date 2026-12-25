import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

COLLECTION_NAME = "shrek-script"

# 1. Scrape
html = requests.get("https://imsdb.com/scripts/Shrek.html", timeout=30).text
script = BeautifulSoup(html, "html.parser").find("pre").get_text()

# 2. Split
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
docs = splitter.create_documents([script], metadatas=[{"source": "Shrek"}])

# 3. Embed and store
embeddings = OllamaEmbeddings(model="nomic-embed-text")
client = QdrantClient(path="./qdrant_db_shrek")

if client.collection_exists(COLLECTION_NAME):
    client.delete_collection(COLLECTION_NAME)  # avoids duplicate chunks on re-run

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=768, distance=Distance.COSINE),
)
store = QdrantVectorStore(client=client, collection_name=COLLECTION_NAME, embedding=embeddings)
store.add_documents(docs)
print(f"Stored {len(docs)} chunks.")
client.close()