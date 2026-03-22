import os
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import llm, db

app = FastAPI()


class QueryRequest(BaseModel):
    query: str


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    file_path = f"temp_{file.filename}"

    with open(file_path, "wb") as f:
        f.write(await file.read())

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_documents(documents)

    db.add_documents(docs)
    db.persist()

    return {"message": "PDF uploaded and indexed successfully"}


@app.post("/ask")
async def ask_question(request: QueryRequest):
    query = request.query
    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(query)
    context = "\n".join([doc.page_content for doc in docs])

    response = llm.invoke(
        f"""
            You are an AI assistant.

            Answer using ONLY the context below.

            Context:
            {context}

            Question:
            {query}
            """
    )

    return {"answer": response.content}
