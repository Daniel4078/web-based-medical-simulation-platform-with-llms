import os
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.document_loaders import UnstructuredFileLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Qdrant
import settings

embeddings = SentenceTransformerEmbeddings(model_name=settings.EMBEDDINGS)

print(embeddings)

loader = DirectoryLoader(settings.DATA_DIR, glob="**/*.pdf", show_progress=True, loader_cls=UnstructuredFileLoader)

documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=70)

docs = text_splitter.split_documents(documents)

qdrant = Qdrant.from_documents(
    docs,
    embeddings,
    path=settings.VECTOR_DB_path,
    collection_name=settings.VECTOR_DB_NAME
)

print("Local Vector DB Successfully Created! at "+str(settings.VECTOR_DB_path))