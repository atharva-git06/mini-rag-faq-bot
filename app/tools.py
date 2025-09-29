import math
from .embed import search_docs
def calculator(query):
    allowed="0123456789.+-*/()% "
    if any(c not in allowed for c in query): return "Only basic arithmetic allowed."
    try: return str(eval(query,{"__builtins__":{}},{"math":math}))
    except: return "Error."
def doc_search(query):
    hits = search_docs(query, top_k=2)  # Get the top-k hits from search_docs
    # Format the results with relevant text from the chunks and document metadata
    return "\n\n".join([f"[{h['id']}]\n{h['text'][:200]}..." for h in hits])  # h['id'] and h['text'] should work now

TOOLS={"calculator":calculator,"doc_search":doc_search}
def list_tools(): return list(TOOLS.keys())
def call_tool(name,arg): return TOOLS[name](arg)
