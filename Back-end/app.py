from langchain_core.messages import HumanMessage
from fastapi import FastAPI
from pydantic import BaseModel
from chatbot import Agent
import warnings
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
import asyncio
# Tắt các cảnh báo
warnings.filterwarnings("ignore")

# Khởi tạo ứng dụng FastAPI
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Khởi tạo chatbot
chatbot = Agent()
config = {
    "configurable": {
        "thread_id": 3
    }
}

# Định nghĩa schema cho dữ liệu đầu vào
class QueryRequest(BaseModel):
    query: str

# Endpoint để khởi tạo lại chatbot
@app.get("/newchat/")
async def new_chat():
    global chatbot
    chatbot = Agent()  # Khởi tạo lại chatbot mới
    return {"message": "ChatBot đã được khởi tạo lại."}

# Endpoint để xử lý câu hỏi
@app.post("/process_query_stream/")
async def process_query_stream(request: QueryRequest):
    global chatbot
    try:
        raw_query = request.query
        # Sử dụng generator để trả về từng phần của câu trả lời
        result = chatbot.graph.invoke(  
            {"question": HumanMessage(content=raw_query)},
            config=config
        )
        response = result["messages"][-1].content
        print("Response content:", response)
        async def generate():
            for word in response.split():
                yield (word + " ").encode("utf-8")
                await asyncio.sleep(0.05)
        return StreamingResponse(generate(), media_type="text/plain")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))