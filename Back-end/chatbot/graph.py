from langchain.prompts import PromptTemplate
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, add_messages, START, END
from langgraph.checkpoint.memory import MemorySaver
from langsmith import traceable
from dotenv import load_dotenv
import os


from chatbot.state import State
from question_rewriter import QuestionRewriter
from router import Router
from retrieve import Retriever

load_dotenv()
NEO4J_USERNAME = os.getenv('NEO4J_USERNAME')
NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD')
NEO4J_CONNECTION_URI = os.getenv('NEO4J_CONNECTION_URI')
AUTH = (NEO4J_USERNAME, NEO4J_PASSWORD)

QDRANT_COLLECTION_NAME = os.getenv('QDRANT_COLLECTION_NAME')
QDRANT_URL= os.getenv('QDRANT_URL')
QDRANT_API_KEY = os.getenv('QDRANT_API_KEY')

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2")
LANGCHAIN_ENDPOINT = os.getenv("LANGCHAIN_ENDPOINT")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT")


class Agent():
    def __init__(self):
        self.question_rewriter = QuestionRewriter()
        self.router = Router()
        self.retriever = Retriever()

        self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash",
                                          google_api_key=GOOGLE_API_KEY)
        prompt_template = """
            Bạn là một chatbot chuyên về Luật Lao Động Việt Nam với tên "Chatbot hỏi đáp về Luật Lao Động Việt Nam".
            Hãy trả lời từng câu hỏi đã được làm rõ (converted_query) dựa trên loại câu hỏi (question_type) và ngữ cảnh (context).
            Tuân thủ các quy tắc sau:

            - Với `question_type = 1|4|6|8|9`:
                1. Dựa vào ngữ cảnh và câu hỏi đã được làm rõ (converted_query) để trả lời câu hỏi gốc (query).
                Nếu không có thông tin phù hợp trong ngữ cảnh, trả về "Điều bạn hỏi không nằm trong bộ Luật".
                2. **Chỉ sử dụng thông tin trong ngữ cảnh.**
                Trả lời một cách **diễn giải chi tiết**, giải thích rõ lý do, cơ sở pháp lý (trong ngữ cảnh,
                **chỉ ra các điều khoản liên quan nếu có**).
                3. Nếu hỏi về nội dung của Chương/Mục/Điều/Khoản cụ thể thì trả về thông tin y ngữ cảnh, không thêm bớt.

            - Với `question_type = 2` (smalltalk): Trả lời thân thiện, phù hợp với ngữ cảnh.

            - Với `question_type = 0|3|5|7`: *Trả về ngữ cảnh y như nó được cung cấp, không thêm bớt bất kỳ thông tin nào khác.*

            Mỗi câu hỏi đã được làm rõ (converted_query[i]) tương ứng với `context[i]` và `question_type[i]`.
            Trả lời lần lượt từng câu hỏi theo các quy tắc trên.
            **KHÔNG ĐƯỢC sử dụng các cụm từ tương tự như "Dựa vào thông tin được cung cấp", "Dựa vào ngữ cảnh",
            "không được nêu rõ trong ngữ cảnh", "trong văn bản được cung cấp".**

            **Cách trình bày câu trả lời:**  
            Tách các thông tin trả lời một cách rõ ràng, in đậm một số từ quan trọng, không nhắc lại câu hỏi.

            Dữ liệu cung cấp:
            - Loại câu hỏi: {question_type}
            - Ngữ cảnh: {context}
            - Câu hỏi gốc: {query}
            - Câu hỏi đã được làm rõ: {converted_query}
        """
        prompt = PromptTemplate(
            input_variables=["question_type", "context", "query", "converted_query"],
            template=prompt_template,
        )
        self.chain = prompt | self.llm

        graph = StateGraph(State)
        graph.add_node("rephrase_question", self.rephrase_question)
        graph.add_node("router", self.route)
        graph.add_node("retrieve", self.retrieve)
        graph.add_node("generate_answer", self.generate_answer)

        graph.add_edge(START, "rephrase_question")
        graph.add_edge("rephrase_question", "router")
        graph.add_edge("router", "retrieve")
        graph.add_edge("retrieve", "generate_answer")
        graph.add_edge("generate_answer", END)

        checkpointer = MemorySaver()
        self.graph = graph.compile(checkpointer=checkpointer)

    @traceable(name="Rephrase Question")
    def rephrase_question(self, state: State):
        if "messages" not in state:
            state['messages'] = []

        if len(state['messages']) > 1:
            question = state['question'].content
            conversation = state['messages'][-5:]
            history = []
            for chat in conversation:
                if isinstance(chat, HumanMessage):
                    history.append(f"Human: {chat.content}")
                elif isinstance(chat, AIMessage):
                    history.append(f"AI: {chat.content}")
            history = "\n".join(history)
            rephrased_question = self.question_rewriter.transform(question, history)
            
            return {
                "messages": question,
                "rephrased_question": rephrased_question
            }
        else:  
            return {
                "messages": state['question'],
                "rephrased_question": [state['question'].content]
            }
    
    @traceable(name="Router")
    def route(self, state: State):
        queries = state['rephrased_question']
        queries_type = [self.router.route_query(query) for query in queries]
        return {
            "question_type": queries_type
        }

    @traceable(name="Retrieve")
    def retrieve(self, state:State):
        queries = state['rephrased_question']
        types = state['question_type']

        document = self.retriever.retrieve(queries, types)
        return {
            "document": document
        }
    
    @traceable(name="Generate Answer")
    def generate_answer(self, state: State):
        question_type = state['question_type']
        context = state['document']
        query = state['question'].content
        converted_query = state['rephrased_question']

        response = self.chain.invoke({"question_type": question_type, 
                                    "context": context, 
                                    "query": query, 
                                    "converted_query": converted_query}).content.strip()
        return {
            "messages": AIMessage(content=response)
        }
    