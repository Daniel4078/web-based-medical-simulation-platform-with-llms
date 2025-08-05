import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import UnstructuredFileLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_qdrant import QdrantVectorStore, RetrievalMode
import settings

print("load embedder")
embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDINGS, model_kwargs=settings.model_kwargs, encode_kwargs=settings.encode_kwargs, show_progress=True)
print(embeddings)

# try load the datatype document for the basic test
loader = DirectoryLoader(settings.DATA_DIR, glob="List of all types of values and their measuring units that PE uses.txt", show_progress=True, loader_cls=UnstructuredFileLoader)
# then harder test
# loader = DirectoryLoader(settings.DATA_DIR, glob="List of all actions that PE can apply on the virtual patient, the environment and the equipments.txt", show_progress=True, loader_cls=UnstructuredFileLoader)
# then all for the rest of the tests
# loader = DirectoryLoader(settings.DATA_DIR, glob="*.txt", show_progress=True, loader_cls=UnstructuredFileLoader)

documents = loader.load()

# check loaded document
print("numer of document loaded: "+str(len(documents)))
# print("example: "+documents[0].page_content[:200])


# this chunking tech is good for generic pure texts in paragraphs and sentences as it splits by ["\n\n", "\n", " ", ""]
# to keep natural paragraphs and lines together. though it will fall with tables.
# text_splitter = RecursiveCharacterTextSplitter(separator="\n\n", chunk_size=1500, chunk_overlap=0) # sets the maximum expected chunk length
text_splitter = CharacterTextSplitter( # this would allow me to do manual dynamic chunk size
    separator="\n\n",
    chunk_size=10, # this is the minimum expected chunk length instead
    chunk_overlap=0,
    length_function=len,
    is_separator_regex=False,
)

# the bert model seems to only allow max input token length of 512, which is about 2500 character
# the unstructued loader accept docx files, though I can convert my documents into Markdown txt files for preserving tables?
# while PDFs are also doable, it may needs advanced chunking due to the long tables with AI support from pinecone and openai to work
# May need to convert word tables into markdown/pure text lists as that removes the worry of chunking deletes too much header context

docs = text_splitter.split_documents(documents)
# checked result of this basic chunking method for tables, completely not recognizable
print("number of chunks: " + str(len(docs)))
print("example: ")
print(docs[2].page_content)

qdrant = QdrantVectorStore.from_documents( # this one does not reset existing documents it seems
    docs,
    embeddings,
    path=settings.VECTOR_DB_path,
    collection_name=settings.VECTOR_DB_NAME
)
print("Local Vector DB Successfully Created! at "+str(settings.VECTOR_DB_path))