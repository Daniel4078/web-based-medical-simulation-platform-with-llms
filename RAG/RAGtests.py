from langchain_core.prompts import PromptTemplate
from unsloth import FastLanguageModel
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface.llms import HuggingFacePipeline
from qdrant_client import QdrantClient, models
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
import settings
import os
import time
import re
import torch
import torch.distributed as dist
from transformers import pipeline
from os.path import dirname, abspath

CompletePathToThisRepoParentFolder = dirname(dirname(dirname(abspath(__file__))))
os.environ['HF_HOME'] = CompletePathToThisRepoParentFolder + '/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = CompletePathToThisRepoParentFolder + '/cache'
os.environ['FASTEMBED_CACHE_PATH'] = CompletePathToThisRepoParentFolder + '/cache'
os.environ["SENTENCE_TRANSFORMERS_HOME"] = CompletePathToThisRepoParentFolder + '/cache'

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=settings.LLM_PATH,
    max_seq_length=3000,  # increase for longer reasoning traces
    fast_inference=True,
    gpu_memory_utilization=0.9,  # Reduce if out of memory
    local_files_only=True,
    cache_dir=CompletePathToThisRepoParentFolder + '/cache',
)
FastLanguageModel.for_inference(model)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=1024, device_map="auto")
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
    retrieval_mode=RetrievalMode.SPARSE,
    # found that hybrid mode seems to prioritize large chunks that can be not relevent
    # set hybrid mode here maybe provide score fusion as a retriever, but not know what score fusion is used.
    # the sparse mode is reliably getting the correct properties, actions and stuff, good for the small query steps
    vector_name='PubMedBERT_Embed',
    sparse_vector_name='BM25',
)

# somehow the smallest chunk (or fusing similiar ones together) still does not help retrive the exact keyword matching
# test what the similiarity score is and change embedder (done, to BM25 and is better)


# testing (all correctly answered with BM25 similarity search 5 chunks)
basic = "User's Question: What are the valid units to use for the SEScalarPressureTimePerVolume datatype?"
harder = "User's Question: What kind of action should I use to apply bleeding to the virtual patient?"
combined = "User's Question: How to request the internal body temperature of the virtual patient?"

# check if requested inspection/test can be answered by a datarequest in the engine
# ask if requestable and what type of request first, then ask to get the suitable parameters.
# prompts in settings

# need to let the retriever see the whole prompt as that also provides context that help find the right
prompt = PromptTemplate.from_template(settings.PROMPT_TEMPLATE)
combine_docs_chain = create_stuff_documents_chain(llm, prompt)

# retriever = db.as_retriever(search_type="mmr", search_kwargs={"k": 10, "fetch_k": 30}, )
# retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 10}, )
# search_kwargs={'filter': {'source':settings.DATA_DIR+'List of all actions that PE can apply on the virtual patient, the environment and the equipments.txt'}}
# qa = create_retrieval_chain(retriever, combine_docs_chain)

print("retrival start")
t = time.time()
# filter_for_basic = settings.generate_filter([0,1,3,7,9,10,11,12,14,15]) # for map question to data request
# RRF_retriver = settings.RRF_search(k=10, fetch_k=30, c=client, fi=filter_for_basic, em=embeddings, sp=sparse)
# qa = create_retrieval_chain(RRF_retriver, combine_docs_chain)
# response = qa.invoke({"input": settings.prompt_tempt_que.format(input="What is the current blood pressure of the virtual patient?")}) # succesfully retrived
# response = qa.invoke({"input": settings.prompt_tempt_que.format(input="How unwell is the patient?")}) # correctly return not modelable
# response = qa.invoke({"input": settings.prompt_tempt_ins.format(input="Perform an electrocardiogram test on the virtual patient.")}) # successfully retrived
# response = qa.invoke({"input": settings.prompt_tempt_ins.format(input="Conduct an DNA test on the virtual patient.")}) # correctly return not modelable

# filter_for_basic = settings.generate_filter([0, 8, 15]) # for map intervention to action
# RRF_retriver = settings.RRF_search(k=10, fetch_k=30, c=client, fi=filter_for_basic, em=embeddings, sp=sparse)
# qa = create_retrieval_chain(RRF_retriver, combine_docs_chain)
# response = qa.invoke({"input": settings.prompt_tempt_int.format(input="""<intervention>
#         <name>needle decompression</name>
#         <method_or_route>A 14-16G intravenous caninula is inserted into the second rib-space in the mid-clavcular line on the left side</method_or_route>
#         <amount_or_dose>The needle is advanced until air can be aspirated into a connecting syringe</amount_or_dose>
#         <application_frequency_or_length>After the needle is withdrawn, the caninula is kept to let air flow out</application_frequency_or_length>
#     </intervention>""")}) # successfully found the correct action class
# response = qa.invoke({"input": settings.prompt_tempt_int.format(input="""<intervention>
#     <name>pressure to bleeding right leg</name>
#     <method_or_route>use bandage</method_or_route>
#     <amount_or_dose>pressure to halve bleeding severity</amount_or_dose>
#     <application_frequency_or_length>at least 10 minutes</application_frequency_or_length>
# </intervention>""")}) # successfully found the correct action class
# response = qa.invoke({"input": settings.prompt_tempt_int.format(input="""<intervention>
#         <name>Administer Epinephrine</name>
#         <method_or_route>Intravenous</method_or_route>
#         <amount_or_dose>1 mg (1 mL of a 1:1000 solution)</amount_or_dose>
#         <application_frequency_or_length>1 mg every 5 minutes</application_frequency_or_length>
#     </intervention>""")}) # its harder as not only need to find out about substance infusion, but also about the substances
# response = qa.invoke({"input": settings.prompt_tempt_int.format(input="""<intervention>
#         <name>apply snakeoil</name>
#         <method_or_route>Intravenous</method_or_route>
#         <amount_or_dose>1 mg (1 mL of a 1:1000 solution)</amount_or_dose>
#         <application_frequency_or_length>1 mg every 5 minutes</application_frequency_or_length>
#     </intervention>""")}) # successfully found that is not modelable

# filter = settings.generate_filter([0, 6]) # for map intervention to conditions
# RRF_retriver = settings.RRF_search(k=10, fetch_k=30, c=client, fi=filter, em=embeddings, sp=sparse)
# qa = create_retrieval_chain(RRF_retriver, combine_docs_chain)
# response = qa.invoke({"input": settings.prompt_tempt_condition.format(input="""<intervention>
#     <name>pressure to bleeding point</name>
#     <method_or_route>Not applicable</method_or_route>
#     <amount_or_dose>pressure to halve bleeding severity</amount_or_dose>
#     <application_frequency_or_length>keep on pressuring</application_frequency_or_length>
# </intervention>""")}) # correctly found it is not modelable!

# filter = settings.generate_filter([0, 2, 4, 5, 13, 14, 15])
# RRF_retriver = settings.RRF_search(k=5, fetch_k=30, c=client, fi=filter, em=embeddings, sp=sparse)
# act_to_command = create_retrieval_chain(RRF_retriver, combine_docs_chain)
# response = act_to_command.invoke({"input": settings.prompt_tempt_action_param.format(request="""<intervention>
#     <name>CPR</name>
#     <method_or_route>Chest compression</method_or_route>
#     <amount_or_dose>Press down the chest for 5 centimeter every press</amount_or_dose>
#     <application_frequency_or_length>120 presses per minute non stop</application_frequency_or_length>
# </intervention>""", action="ChestCompressionAutomated")}) # working well


filter = settings.generate_filter([0, 1, 3, 5, 7, 9, 10, 11, 12])
RRF_retriver = settings.RRF_search(k=5, fetch_k=30, c=client, fi=filter, em=embeddings, sp=sparse)
req_to_param = create_retrieval_chain(RRF_retriver, combine_docs_chain)
response = req_to_param.invoke({"input": settings.prompt_tempt_request_param.format(
    request="What is the current blood pressure of the virtual patient?", category="eDataRequest_category.Physiology")})

# for basic question:
# 1330 seconds with helper functions and huatuoskywork (maybe due to lack of cache?), mmr select 5 chunk from 15 retrieved
# if mmr select 3 from 10, uses only 207 seconds
# for harder question: 470 seconds correct with 3 chunks.
# for hardest question: 258 seconds with 3 chunks but wrong, 257 seconds using 5 chunks got it wrong. The core temperature/ internal temperature has the temperature part that is repeated too many times in some unrelated chunks and causes wrong retrival.
# print(response.keys())
print("answer = " + response['answer'])

# s = re.findall(r'<category>([\S\s]+?)<\/category>', response['answer'])
# s = re.findall(r'<action_name>([\S\s]+?)<\/action_name>', response['answer'])
# s = re.findall(r'<attributes>(?:([\w_]+:[\w\d]+), )*([\w_]+:[\w\d]+)<\/attributes>', response['answer'])
# s = re.findall(r'<properties>(?:([\w_]+:[\w\d]+), )*([\w_]+:[\w\d]+)<\/properties>', response['answer'])
s = re.findall(
    r'<category>eDataRequest_category.(\w*)<\/category>\n<compartment>(\w*)<\/compartment>\n<action>(\w*)<\/action>\n<substance>(\w*)<\/substance>\n<property>(\w*)<\/property>\n<datatype>([\w\d]*)<\/datatype>',
    response['answer'])

name = s[-1] if len(s) != 0 else "None"
print(name)
# print("doc = "+response['context'][0].metadata['source'])
print("time taken (seconds): " + str(time.time() - t))

# maybe implement that the RAG can also find the correct condition to set up the initial state.
dist.destroy_process_group()
