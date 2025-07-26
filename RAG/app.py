from langchain import PromptTemplate
from langchain_community.llms import LlamaCpp
from langchain.chains import RetrievalQA
from langchain_community.embeddings import SentenceTransformerEmbeddings
# from fastapi import FastAPI, Request, Form, Response
# from fastapi.responses import HTMLResponse
# from fastapi.templating import Jinja2Templates
# from fastapi.staticfiles import StaticFiles
# from fastapi.encoders import jsonable_encoder
from qdrant_client import QdrantClient
from langchain_community.vectorstores import Qdrant # deprecation warning!
from langchain_qdrant import QdrantVectorStore, RetrievalMode
import settings
import json


# app = FastAPI()

# templates = Jinja2Templates(directory="templates")
# app.mount("/static", StaticFiles(directory="static"), name="static"

llm = LlamaCpp(
    model_path= settings.LLM_PATH,
    temperature=0.3,
    max_tokens=2048,
    top_p=1
)

print("LLM Initialized....")

embeddings = SentenceTransformerEmbeddings(model_name=settings.EMBEDDINGS)

client = QdrantClient(path=settings.VECTOR_DB_path)

db = QdrantVectorStore(client=client, embeddings=embeddings, collection_name=settings.VECTOR_DB_NAME)

prompt = PromptTemplate(template=settings.PROMPT_TEMPLATE, input_variables=['context', 'question'])

retriever = db.as_retriever(search_kwargs={"k":1})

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

chain_type_kwargs = {"prompt": prompt}
qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True, chain_type_kwargs=chain_type_kwargs, verbose=True)
response = qa(query)
print(response)
print("answer = "+response['result'])
print("source_document = "+response['source_documents'][0].page_content)
print("doc = "+response['source_documents'][0].metadata['source'])