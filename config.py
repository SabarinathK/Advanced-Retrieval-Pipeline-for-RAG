from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv(override=True)


PERSIST_DIR = "./chroma_db"

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

db = Chroma(
    collection_name="prodrag",
    persist_directory=PERSIST_DIR,
    embedding_function=embeddings,
)

llm = ChatGroq(model="llama3-8b-8192", temperature=0)
