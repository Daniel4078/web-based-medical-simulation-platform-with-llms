from langchain_core.prompts import PromptTemplate
from unsloth import FastLanguageModel
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface.llms import HuggingFacePipeline
from langchain_community.document_transformers import LongContextReorder
import numpy as np
from qdrant_client import QdrantClient, models
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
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
os.environ['FASTEMBED_CACHE_PATH'] = '/vol/bitbucket/jw2824/cache'
os.environ["SENTENCE_TRANSFORMERS_HOME"] = '/vol/bitbucket/jw2824/cache'

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=settings.LLM_PATH,
    max_seq_length=3000,  # increase for longer reasoning traces
    # load_in_4bit=True,
    fast_inference=True,
    # max_lora_rank=32,  # Larger rank = smarter, but slower
    gpu_memory_utilization=0.9,  # Reduce if out of memory
    local_files_only=True,
    cache_dir="/vol/bitbucket/jw2824/cache",
)
FastLanguageModel.for_inference(model)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=1024,
                device_map="auto")  # we are not looking for long answers
llm = HuggingFacePipeline(pipeline=pipe)

print("LLM Initialized....")
print("load embedders")
embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDINGS, model_kwargs=settings.model_kwargs,
                                   encode_kwargs=settings.encode_kwargs, show_progress=True)
sparse = FastEmbedSparse(providers=["CUDAExecutionProvider"], cuda=True)
print("done")
client = QdrantClient(path=settings.VECTOR_DB_path)
db = QdrantVectorStore(
    client=client,
    collection_name=settings.VECTOR_DB_NAME,
    embedding=embeddings,
    sparse_embedding=sparse,
    retrieval_mode=RetrievalMode.HYBRID,
    # set hybrid mode here maybe provide score fusion as a retriever, but not know what score fusion is used.
    vector_name='PubMedBERT_Embed',
    sparse_vector_name='BM25',
)
# retriever = db.as_retriever(search_type="mmr", search_kwargs={"k": 10, "fetch_k": 30}, )
retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 5}, )


# search_kwargs={'filter': {'source':'/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/RAG/data/List of all actions that PE can apply on the virtual patient, the environment and the equipments.txt'}}

# somehow the smallest chunk (or fusing similiar ones together) still does not help retrive the exact keyword matching, testing what the similiarity score is and change embedder (done, to BM25 and is better)
# need to test searchtype_mmr, supports “similarity” (default), “mmr”, or “similarity_score_threshold”
# k: Amount of documents to return (Default: 4) 
# score_threshold: Minimum relevance threshold for similarity_score_threshold
# fetch_k: Amount of documents to pass to MMR algorithm (Default: 20)
# lambda_mult: Diversity of results returned by MMR; 1 for minimum diversity and 0 for maximum. (Default: 0.5)
# filter: Filter by document metadata
# Maximal marginal relevance optimizes for similarity to the query AND diversity among selected documents, is better as my document mentions a lot of key words repetitively.

# customize retriver function for hybrid search
# query_text = " revent 80 cfm"
# search_results = RRF_search(client, settings.VECTOR_DB_NAME, query_text)
def RRF_search(client, collection_name, query_text, alpha=60, default_rank=1000):
    """
    Optimized Reciprocal Rank Fusion (RRF) using NumPy for large rank lists.
    :param rank_lists: A list of rank lists. Each rank list should be a list of (item, rank) tuples.
    :param alpha: The parameter alpha used in the RRF formula. Default is 60.
    :param default_rank: The default rank assigned to items not present in a rank list. Default is 1000.
    :return: Sorted list of items based on their RRF scores.
    """
    # # Compute sparse and dense vectors
    query_sparse_vectors = sparse.embed([query_text])
    query_dense_vector = embeddings.embed_documents([query_text])

    search_results = client.search_batch(
        collection_name=collection_name,
        requests=[
            models.SearchRequest(
                vector=models.NamedVector(
                    name="PubMedBERT_Embed",
                    vector=query_dense_vector[0].tolist(),
                ),
                limit=10,
            ),
            models.SearchRequest(
                vector=models.NamedSparseVector(
                    name="BM25",
                    vector=models.SparseVector(
                        indices=query_sparse_vectors[0].indices.tolist(),
                        values=query_sparse_vectors[0].values.tolist(),
                    ),
                ),
                limit=10,
            ),
        ],
    )

    rank_lists = [(point.id, rank + 1) for rank, point in enumerate(search_results)]
    # Consolidate all unique items from all rank lists
    all_items = set(item for rank_list in rank_lists for item, _ in rank_list)

    # Create a mapping of items to indices
    item_to_index = {item: idx for idx, item in enumerate(all_items)}

    # Initialize a matrix to hold the ranks, filled with the default rank
    rank_matrix = np.full((len(all_items), len(rank_lists)), default_rank)

    # Fill in the actual ranks from the rank lists
    for list_idx, rank_list in enumerate(rank_lists):
        for item, rank in rank_list:
            rank_matrix[item_to_index[item], list_idx] = rank

    # Calculate RRF scores using NumPy operations
    rrf_scores = np.sum(1.0 / (alpha + rank_matrix), axis=1)

    # Sort items based on RRF scores
    sorted_indices = np.argsort(-rrf_scores)  # Negative for descending order

    # Retrieve sorted items
    sorted_items = [(list(item_to_index.keys())[idx], rrf_scores[idx]) for idx in sorted_indices]

    return client.retrieve(
        collection_name=collection_name, ids=[item[0] for item in sorted_items]
    )


# testing (all correctly answered with BM25 similarity search 5 chunks)
basic = "User's Question: What are the valid units to use for the SEScalarPressureTimePerVolume datatype?"
harder = "User's Question: What kind of action should I use to apply bleeding to the virtual patient?"
combined = "User's Question: How to request the internal body temperature of the virtual patient?"

# test prompt for determinating if requested inspection/test can be answered by a datarequest in the engine. one strategy is to directly ask if requestable+what parameters/command to use (may need a lot of correctly retrived chunks at the same time); or ask if requestable and what type of request first, then ask to get the suitable parameters.
prompt_tempt_ins = """The Pulse Physiology Engine is simulating a virtual patient, and the user named a medical inspection to be conducted on the virtual patient.
Figure out if the following medical inspection's result can be requested from the Pulse Physiology Engine by creating a "SEDataRequest" object:
Inspection: {input}
If the Pulse Physiology Engine does not provide a property that can reflect the medical inspection's result, you should output <use_engine>False</use_engine>.
Otherwise, you should output <use_engine>True</use_engine> and the eDataRequest_category of the "SEDataRequest" object that should be used."""
prompt_tempt_que = """The Pulse Physiology Engine is simulating a virtual patient, and the user asked a question about the virtual patient's current status.
Figure out if the following user's query can be exactly answered by creating a "SEDataRequest" object and request the Pulse Physiology Engine to retrieve certain data: 
User's question: {input}
If the Pulse Physiology Engine does not provide any property that exactly answers the the user's query, you should output <use_engine>False</use_engine>.
Otherwise, you should output <use_engine>True</use_engine> and the eDataRequest_category of the "SEDataRequest" object that should be used."""

prompt_tempt_int = """The Pulse Physiology Engine is simulating a virtual patient, and the user requested to apply the following medical intervention on the virtual patient:
{intervention}
Figure out if the given intervention can be simulated by the Pulse Physiology Engine by creating and applying an action object of a certain subclass under SEAction.
If an action can be used to simulate the given intervention, you should output the SEAction subclass of the action like these two example: <action_name>Hemorrhage</action_name>; <action_name>TensionPneumothorax</action_name>
then list all of its properties that should be set in this format:<properties>[property1, property2, ...]</properties>"""
intervention_template = """<intervention>
    <name>{name}</name>
    <method_or_route>{method}</method_or_route>
    <amount_or_dose>{dose}</amount_or_dose>
    <application_frequency_or_length>{frequency}</application_frequency_or_length>
</intervention>"""

# need to let the retriever see the whole prompt as that also provides context that help find the right
# the retrieval chain with helper functions
prompt = PromptTemplate.from_template(settings.PROMPT_TEMPLATE)
combine_docs_chain = create_stuff_documents_chain(llm, prompt)
qa = create_retrieval_chain(retriever, combine_docs_chain)

print("retrival start")
t = time.time()

response = qa.invoke(
    {"input": prompt_tempt_que.format(input="What is the current skin temperature of the virtual patient?")})
# response = qa.invoke({"input": combined})
# response = qa.invoke({"input": prompt_tempt_int.format(instruction=query)})
print("time taken (seconds): " + str(time.time() - t))
# for basic question:
# 1330 seconds with helper functions and huatuoskywork (maybe due to lack of cache?), mmr select 5 chunk from 15 retrieved
# if mmr select 3 from 10, uses only 207 seconds
# for harder question: 470 seconds correct with 3 chunks.
# for hardest question: 258 seconds with 3 chunks but wrong, 257 seconds using 5 chunks got it wrong. The core temperature/ internal temperature has the temperature part that is repeated too many times in some unrelated chunks and causes wrong retrival.
print(response.keys())
print("answer = " + response['answer'])
# rint("doc = "+response['context'][0].metadata['source'])

# may be test if the RAG can successfully find the correct condition to set up the initial state.
dist.destroy_process_group()
