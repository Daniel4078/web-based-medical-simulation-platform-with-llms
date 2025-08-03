VECTOR_DB_path = "/vol/bitbucket/jw2824/individual/vector_db"
VECTOR_DB_NAME = "vector_db"
DATA_DIR = "/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/RAG/data/"
EMBEDDINGS = "/vol/bitbucket/jw2824/individual/PubMedBERT_Embed"
LLM_PATH = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"
PROMPT_TEMPLATE = """<|start_header_id|>system<|end_header_id|>Given the following pieces of context information:
<context>
{context}
</context>
{input}
If you don't know the answer, don't try to make up an answer. Your answer should be concise.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"""