VECTOR_DB_path = "/vol/bitbucket/jw2824/individual/vector_db"
VECTOR_DB_NAME = "vector_db"
DATA_DIR = "/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/RAG/data/"
EMBEDDINGS = "/vol/bitbucket/jw2824/individual/PubMedBERT_Embed"
SPASE = "/vol/bitbucket/jw2824/individual/BM25"
LLM_PATH = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"
model_kwargs = {'device': 'cuda', 'local_files_only': True, 'similarity_fn_name': 'cosine'}
encode_kwargs = {'normalize_embeddings': False, }
PROMPT_TEMPLATE = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>Given the following pieces of context information:
<context>
{context}
</context>

{input}
If the context given does not contain the answer, just say you don't know.
You should not generate code solution! You should directly answer the question concisely!<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"""