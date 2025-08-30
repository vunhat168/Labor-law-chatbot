from typing import TypedDict, Annotated, List
from langchain_core.messages import AnyMessage, HumanMessage
from langchain.schema import Document
from langgraph.graph import add_messages

class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    question: HumanMessage
    document: str   
    rephrased_question: List[str]
    question_type: List[int]