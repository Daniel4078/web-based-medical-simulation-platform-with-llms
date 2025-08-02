# from langchain import PromptTemplate # deprecated
from langchain_core.prompts import PromptTemplate
# from langchain_community.llms import LlamaCpp
from unsloth import FastLanguageModel
from langchain.chains import RetrievalQA # deprecated
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface.llms import HuggingFacePipeline
from langchain_community.document_transformers import LongContextReorder
# from fastapi import FastAPI, Request, Form, Response
# from fastapi.responses import HTMLResponse
# from fastapi.templating import Jinja2Templates
# from fastapi.staticfiles import StaticFiles
# from fastapi.encoders import jsonable_encoder
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore, RetrievalMode
import settings
import json
import os
import time
import torch
import torch.distributed as dist
from transformers import pipeline

os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'
# app = FastAPI()

# templates = Jinja2Templates(directory="templates")
# app.mount("/static", StaticFiles(directory="static"), name="static"

# llm = LlamaCpp(
#     model_path=settings.LLM_PATH,
#     n_gpu_layers=-1,
#     temperature=0.3,
#     max_tokens=2048,
#     top_p=1
# )

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=settings.LLM_PATH,
    max_seq_length=4096,  # increase for longer reasoning traces
    # load_in_4bit=True,
    fast_inference=True,
    # max_lora_rank=32,  # Larger rank = smarter, but slower
    gpu_memory_utilization=0.7,  # Reduce if out of memory
    local_files_only=True,
    cache_dir="/vol/bitbucket/jw2824/cache",
)
FastLanguageModel.for_inference(model)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=2048, device_map="auto")
llm = HuggingFacePipeline(pipeline=pipe)

print("LLM Initialized....")

model_kwargs = {'device': 'cuda', 'local_files_only': True}
embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDINGS, model_kwargs=model_kwargs, show_progress=True)

client = QdrantClient(path=settings.VECTOR_DB_path)

db = QdrantVectorStore(client=client, embedding=embeddings, collection_name=settings.VECTOR_DB_NAME, retrieval_mode=RetrievalMode.DENSE) # experiment with the DENSE, the more complex Sparse and hybrid, needs

prompt = PromptTemplate.from_template(settings.PROMPT_TEMPLATE)

retriever = db.as_retriever(search_type="mmr", search_kwargs={"k": 5, "fetch_k": 15}, )
# retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 5}, )
# need to test searchtype_mmr, supports “similarity” (default), “mmr”, or “similarity_score_threshold”
# k: Amount of documents to return (Default: 4) 
# score_threshold: Minimum relevance threshold for similarity_score_threshold
# fetch_k: Amount of documents to pass to MMR algorithm (Default: 20)
# lambda_mult: Diversity of results returned by MMR; 1 for minimum diversity and 0 for maximum. (Default: 0.5)
# filter: Filter by document metadata
# Maximal marginal relevance optimizes for similarity to the query AND diversity among selected documents, is better as my document mentions a lot of key words repetitively.

# @app.get("/", response_class=HTMLResponse)
# async def read_root(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})

# @app.post("/get_response")
# async def get_response(query: str = Form(...)):
#     chain_type_kwargs = {"prompt": prompt}
#     qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True, chain_type_kwargs=chain_type_kwargs, verbose=True)
#     response = qa(query)
#     print(response)
#     answer = response['result']
#     source_document = response['source_documents'][0].page_content
#     doc = response['source_documents'][0].metadata['source']
#     response_data = jsonable_encoder(json.dumps({"answer": answer, "source_document": source_document, "doc": doc}))
#     res = Response(response_data)
#     return res

# put these set up code at the start of the hybrid agent code, so the main loop of hybrid agent can directly call the get response
# function in its own scope and thread after user inputs to output suggested

# testing
basic = "What are the valid units to use for the SEScalarPressureTimePerVolume datatype?"
harder = "What kind of action should I use to apply bleeding to the virtual patient?"
combined = "How to request the internal body temperature of the virtual patient?"

# test prompt for determinating if requested inspection/test can be answered by a datarequest in the engine. one strategy is to directly ask if requestable+what parameters/command to use (may need a lot of correctly retrived chunks at the same time); or ask if requestable and what type of request first, then ask to get the suitable parameters.
# do one experiment and record result!
prompt_tempt_ins = """The Pulse Physiology Engine is simulating a virtual patient, and the user named a medical inspection to be conducted on the virtual patient.
Figure out if the medical inspection's result can be requested from the Pulse Physiology Engine by creating a "SEDataRequest" object, 
using the following pieces of retrieved context information extracted from the Pulse Physiology Engine's instruction manual:
<context>
{context}
</context>

Figure out if the following medical inspection's result can be requested from the Pulse Physiology Engine by creating a "SEDataRequest" object. 
<inspection_name>
{input}
</inspection_name>
If that is true, you should also output the category of the "SEDataRequest" object that should be used.
Your answer must be detailed and well explained. If you don't know the answer, just say that you don't know, don't make up an answer.
Answer:
"""
prompt_tempt_que = """The Pulse Physiology Engine is simulating a virtual patient, and the user asked a general question about the virtual patient's current status.
Figure out if the user's question can be answered by creating a "SEDataRequest" object and request the Pulse Physiology Engine to retrieve certain data, 
using the following pieces of retrieved context information extracted from the Pulse Physiology Engine's instruction manual:
<context>
{context}
</context>

Figure out if the following user's question can be answered by creating a "SEDataRequest" object and request the Pulse Physiology Engine to retrieve certain data, 
<question>
{input}
</question>
If that is true, you should also output the category of the "SEDataRequest" object that should be used.
Your answer must be detailed and well explained. If you don't know the answer, just say that you don't know, don't make up an answer.
Answer:
"""
# the retrival chain
if False:
    reordering = LongContextReorder()
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    def extract_in(query): # the helper functions do not need this, this is to tell the retriver to use the input part of the invoke query to get context
        return str(query['input'])
    qa = (
        {
            "context": extract_in | retriever | reordering.transform_documents | format_docs,
            "input": RunnablePassthrough(),
        }
        | prompt
        | llm
    )

# use helper functions
combine_docs_chain = create_stuff_documents_chain(llm, prompt)
qa = create_retrieval_chain(retriever, combine_docs_chain)

print("retrival start")
t = time.time()
response = qa.invoke({"input": combined})
# chain_type_kwargs = {"prompt": prompt}
# qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True, chain_type_kwargs=chain_type_kwargs, verbose=True)
# response = qa(basic)
print("time taken (seconds): " + str(time.time() - t))
# for basic question:
# 1330 seconds with helper functions and huatuoskywork, mmr select 5 chunk from 15 retrived
# if mmr select 3 from 10, uses only 207 seconds
# for harder question: 470 seconds correct with 3 chunks.
# for hardest question: 258 seconds with 3 chunks but wrong, 257 seconds using 5 chunks got it wrong. The core temperature/ internal temperature has the temperature part that is repeated too many times in some unrelated chunks and causes wrong retrival.
print(response.keys())
print("answer = "+response['answer'])
# rint("doc = "+response['context'][0].metadata['source'])

# may be test if the RAG can successfully find the correct condition to set up the initial state.
dist.destroy_process_group()