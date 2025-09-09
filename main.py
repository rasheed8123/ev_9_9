from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
import os
from dotenv import load_dotenv

# Updated LangChain imports
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredHTMLLoader,
)
from langchain_community.llms import OpenAI  

from langchain.text_splitter import RecursiveCharacterTextSplitter  
from langchain.chains import RetrievalQA


load_dotenv()


openai_api_key = os.getenv("OPENAI_API_KEY")

if not openai_api_key:  
    raise ValueError("OPENAI_API_KEY environment variable not set")     

app = FastAPI()


embeddings = OpenAIEmbeddings() 
vector_store = Chroma(embedding_function=embeddings, persist_directory="vector_store")
vector_store.persist()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
llm = OpenAI(temperature=0)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)

class QueryRequest(BaseModel):
    query: str  


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        print(f"Received file: {file.filename}, content type: {file.content_type}")
        if file.content_type == "application/pdf":
            loader = PyMuPDFLoader(file.file)
        elif file.content_type in ["application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/msword"]:
            loader = UnstructuredWordDocumentLoader(file.file)
        elif file.content_type == "text/html":
            loader = UnstructuredHTMLLoader(file.file)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")

        documents = loader.load()
        texts = text_splitter.split_documents(documents)
        vector_store.add_documents(texts)
        vector_store.persist()
        return {"message": "Document uploaded and processed successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@app.get("/documents/")
async def list_documents():
    try:
        # This is a placeholder. Actual implementation would list documents from the vector store or metadata store.
        return {"documents": ["doc1.pdf", "doc2.docx", "doc3.html"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
async def query_document(request: QueryRequest):
    try:
        response = qa_chain.run(request.query)
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) 



@app.get("/health")
async def health_check():
    return JSONResponse(content={"status": "healthy"})  

