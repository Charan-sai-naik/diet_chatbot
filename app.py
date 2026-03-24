import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pymongo import MongoClient
from datetime import datetime,UTC
from fastapi import FastAPI
import fastapi.middleware.cors as cors
from pydantic import BaseModel


load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
mongo_uri = os.getenv("MONGO_URI")

client = MongoClient(mongo_uri)
db = client["chat"]
collection = db["users"]

app = FastAPI()
class ChatRequest(BaseModel):
    user_id: str
    question: str

app.add_middleware(
    cors.CORSMiddleware,
    allow_origins = ["*"],
    allow_methods = ["*"],
    allow_headers = ["*"],
    allow_credentials = True,
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system","you are a diet specialist,give me the output accordingly"),
        ("placeholder", "{history}"),
        ("user","{question}")
    ]
)

llm = ChatGroq(api_key = groq_api_key,model = "openai/gpt-oss-20b")

chain = prompt | llm

# user_id = 'charan'

def get_history(user_id):
    chats = collection.find({"user_id":user_id}).sort("timestamp",1)
    history = []
    for chat in chats:
        # if chat['role'] == "bot":
        #     chat['role'] = "ai"
        history.append((chat['role'],chat["message"]))
    return history

@app.get("/")
def home():
    return "Welcome to the diet specialist bot"

@app.post("/chat")
def chat(request: ChatRequest):
    history = get_history(request.user_id)
    response = chain.invoke({"history":history, "question":request.question})
    collection.insert_one({
        "user_id" : request.user_id,
        "role" : "user",
        "message" : request.question,
        "timestamp" : datetime.now(UTC)
    })

    collection.insert_one({
        "user_id":request.user_id,
        "role" : "ai",
        "message" : response.content,
        "timestamp" : datetime.now(UTC)

    })    
    return {"response": response.content}
