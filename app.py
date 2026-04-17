from fastapi import FastAPI
from pydantic import BaseModel
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv

from transformers import pipeline

load_dotenv()

app = FastAPI()

# Load embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Load DB
db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever()

# Load local model
generator = pipeline("text-generation", model="gpt2")

class Query(BaseModel):
    question: str

@app.get("/")
def home():
    return {"message": "RAG API is running"}

@app.post("/ask")
def ask(query: Query):
    try:
        docs = retriever.invoke(query.question)

        context = "\n".join([doc.page_content for doc in docs])

        prompt = f"""
        Answer the question based on the context:

        {context}

        Question: {query.question}
        """

        response = generator(prompt, max_length=200)

        result = response[0]["generated_text"]
        cleaned = result.split("Question:")[-1]
        return {"answer": cleaned.strip()}

        
    except Exception as e:
        return {"error": str(e)}