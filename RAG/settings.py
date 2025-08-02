VECTOR_DB_path = "/vol/bitbucket/jw2824/individual/vector_db"
VECTOR_DB_NAME = "vector_db"
DATA_DIR = "/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/RAG/data/"
EMBEDDINGS = "/vol/bitbucket/jw2824/individual/PubMedBERT_Embed"
LLM_PATH = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"
PROMPT_TEMPLATE = """Use the following pieces of information to answer the user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}
Question: {input}

Only return the helpful answer. Answer must be detailed and well explained.
Helpful answer:
"""