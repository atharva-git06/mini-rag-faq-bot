from .tools import call_tool
from .intent_tf import predict_intent
from .embed import search_docs  # Import the search_docs function

SYSTEM_PROMPT = """You are a helpful agent. Use ReAct:
Available tools: {tools}.
"""

def run_agent(user_query: str) -> str:
    # Predict the intent of the user query
    intent = predict_intent(user_query)
    tool = None
    response = ""

    # If the intent is 'doc', use the doc_search tool to fetch relevant content
    if intent == "doc":
        response = search_docs(user_query, top_k=2)  # Get relevant document chunks
        response = "\n\n".join([f"[{r['id']}]\n{r['text'][:200]}..." for r in response])  # Prepare response with chunked content
    elif intent == "calc":
        tool = "calculator"

    # If a tool is identified, call it
    if tool:
        observation = call_tool(tool, user_query)
        response = f"Action: {tool} | {user_query}\nObservation: {observation}"

    # If the response is still empty, generate a fallback answer using the LLM
    if not response:
        response = "Sorry, I couldn't find relevant information."

    return response
