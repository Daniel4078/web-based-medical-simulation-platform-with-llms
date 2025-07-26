import os
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.document_loaders import UnstructuredFileLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Qdrant # deprecation warning!
from langchain_qdrant import QdrantVectorStore, RetrievalMode
import settings

embeddings = SentenceTransformerEmbeddings(model_name=settings.EMBEDDINGS)

print(embeddings)

# try directly load all docxs with tables.
loader = DirectoryLoader(settings.DATA_DIR, show_progress=True, loader_cls=UnstructuredFileLoader, use_multithreading=True)

documents = loader.load()

# check loaded document
print(len(documents))
print(docs[0].page_content[:700])


# this chunking tech is good for generic pure texts in paragraphs and sentences as it splits by ["\n\n", "\n", " ", ""]
# to keep natural paragraphs and lines together. though it will fall with tables.
# text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=70)

# the unstructued loader accept docx files, though I can convert my documents into Markdown txt files for preserving tables?
# while PDFs are also doable, it may needs advanced chunking due to the long tables with AI support from pinecone and openai to work
# May need to convert word tables into markdown/pure text lists as that removes the worry of chunking deletes too much header context

docs = text_splitter.split_documents(documents)
# check result of this basic chunking method
print(docs[0])
print(docs[50])

# qdrant = QdrantVectorStore.from_documents(
#     docs,
#     embeddings,
#     path=settings.VECTOR_DB_path,
#     collection_name=settings.VECTOR_DB_NAME
# )
#
# print("Local Vector DB Successfully Created! at "+str(settings.VECTOR_DB_path))