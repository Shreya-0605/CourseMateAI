from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import JinaEmbeddings
load_dotenv()
embedding_model = JinaEmbeddings()

test_embedding = embedding_model.embed_query("This is a test sentence.")
print("Jina embedding works!")
print("Vector length:", len(test_embedding))