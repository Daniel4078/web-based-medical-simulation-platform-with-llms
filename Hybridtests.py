import sys

sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/engine/src/python')
sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/builds/Innerbuild/src/python')

from pulse.engine.PulseEngine import PulseEngine
import pulse.cdm.engine as engine
import pulse.cdm.patient as patient
import pulse.cdm.scalars as scalars
import pulse.cdm.patient_actions as actions
import pulse.cdm.patient_conditions as conditions
from langchain import PromptTemplate
from langchain_community.llms import LlamaCpp
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore, RetrievalMode
import json
from unsloth import FastLanguageModel
import torch
import torch.distributed as dist
import os
import time
import re
import pandas as pd
from transformers.utils import logging

# set up the agent and RAG
logging.set_verbosity_error()  # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'
os.environ["SENTENCE_TRANSFORMERS_HOME"] = '/vol/bitbucket/jw2824/cache'
RAG_embed = "/vol/bitbucket/jw2824/individual/PubMedBERT_Embed"
RAG_model = "/vol/bitbucket/jw2824/individual/RAG/BioMistral-7B.Q4_K_M.gguf"
model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"
DATA_DIR = "/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/RAG/data/"
VECTOR_DB_path = "/vol/bitbucket/jw2824/individual/vector_db"
VECTOR_DB_NAME = "vector_db"
PROMPT_TEMPLATE = """Use the following pieces of information to answer the user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}
Question: {question}

Only return the helpful answer. Answer must be detailed and well explained.
Helpful answer:
"""

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id,
    max_seq_length=4096,  # increase for longer reasoning traces
    fast_inference=True,
    gpu_memory_utilization=1,  # Reduce if out of memory
    local_files_only=True,
    cache_dir="/vol/bitbucket/jw2824/cache",
)
FastLanguageModel.for_inference(model)

RAG = LlamaCpp(
    model_path=RAG_model,
    temperature=0.3,
    max_tokens=2048,
    top_p=1
)
model_kwargs = {'device': 'cuda', 'local_files_only': True}
Embeder = HuggingFaceEmbeddings(model_name=RAG_embed, model_kwargs=model_kwargs)
client = QdrantClient(path=VECTOR_DB_path)

db = QdrantVectorStore(client=client, embeddings=Embeder, collection_name=VECTOR_DB_NAME)

prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=['context', 'question'])

retriever = db.as_retriever(search_kwargs={"k":1})

def retrive(message):
    return

def getreply(messages):
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(
        model.device)
    prompt_length = inputs.shape[-1]
    outputs = model.generate(input_ids=inputs, max_new_tokens=4096)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return reply

# set up engine
pulse = PulseEngine(data_root_dir="/vol/bitbucket/jw2824/Pulse/builds/install/bin")
pc = engine.SEPatientConfiguration()
pc.set_data_root_dir("/vol/bitbucket/jw2824/Pulse/builds/install/bin")
pulse.set_log_filename("Hybrid.log")
pulse.log_to_console(True)

# capture events happened, prepare to further provide info than pure requested data
class MyEventHandler(engine.IEventHandler):
    __slots__ = ["current"]

    def __init__(self):
        super().__init__()
        self.current = [[engine.eEvent(i), False, None] for i in range(51)]

    def handle_event(self, change: engine.SEEventChange):
        self.current[change.event.value] = [change.event, change.active, change.sim_time]

events = MyEventHandler()
pulse.set_event_handler(events)

# list the four scenarios
pc.set_patient_file("/vol/bitbucket/jw2824/Pulse/builds/install/bin/patients/StandardMale.json")
# and the corrisponding initial states
# prepare storing results
data = pd.read_excel("Hybrid.xlsx", dtype=str)
# the main loop starts
# user input intervention or inspection, prefixed for testing
# RAG parse and output command (parameters?) for PE
# ?user validate the command or ask for repeat?
# run the command and advance simulation
# parse data requested and event happened from PE and feed to agent
# agent update state accordingly and output to user

# store results and cleanup
data.to_excel("Hybrid.xlsx", index=False, index_label=False)
print("saved result to: Hybrid.xlsx")
pulse.clear()
dist.destroy_process_group()