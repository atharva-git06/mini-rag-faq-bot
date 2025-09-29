from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path
from .memory import cache_embedding, get_embedding

# Load SentenceTransformer model
_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Function to embed text using SentenceTransformer
def embed_text(text): 
    return _model.encode([text], normalize_embeddings=True)[0].tolist()

# Function to calculate cosine similarity between two vectors
def cosine(a, b): 
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

# Function to load knowledge documents (from .md files)
def load_knowledge_docs():
    docs = []
    base = Path("data/knowledge")  # Path to the knowledge base
    for p in base.glob("*.md"):  # Loop through all markdown files
        docs.append({"id": p.name, "text": p.read_text()})  # Store doc id and text
    return docs

# Function to split long documents into smaller chunks (e.g., by sentences)
def split_text_into_chunks(text, chunk_size=1000):  # Increase the chunk size to 1000
    sentences = text.split("\n")
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk) + len(sentence) < chunk_size:
            current_chunk += sentence + "\n"
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + "\n"
    if current_chunk:
        chunks.append(current_chunk.strip())  # Append last chunk if needed
    return chunks

# Function to ensure embeddings are generated and cached for all documents
def ensure_doc_embeddings():
    docs = load_knowledge_docs()  # Load documents from the knowledge base
    all_chunks = []
    
    for d in docs:
        chunks = split_text_into_chunks(d["text"])  # Split the document into chunks
        # Cache embeddings for each chunk of the document
        for i, chunk in enumerate(chunks):
            chunk_id = f"{d['id']}_chunk_{i}"
            if get_embedding(chunk_id) is None:  # Check if embedding is not cached
                print(f"Embedding document chunk: {chunk_id}")  # Log embedding process
                cache_embedding(chunk_id, embed_text(chunk))  # Cache the chunk's embedding
        all_chunks.extend(chunks)  # Collect all chunks for later search
    return docs  # Return docs, but it's not used in search_docs anymore

# Function to search documents based on query using cosine similarity
def search_docs(query, top_k=5):  # Increase top_k to return more results
    docs = ensure_doc_embeddings()  # Ensure embeddings are cached
    qv = embed_text(query)  # Get query embedding
    
    scored = []
    # Loop through each document and compare with query using cosine similarity
    for d in docs:
        chunks = split_text_into_chunks(d["text"])  # Split document into chunks
        for i, chunk in enumerate(chunks):
            chunk_id = f"{d['id']}_chunk_{i}"
            doc_embedding = get_embedding(chunk_id)  # Get cached chunk embedding
            similarity = cosine(qv, doc_embedding)  # Calculate similarity between query and chunk
            print(f"Query: {query} | Document Chunk: {chunk_id} | Similarity: {similarity}")  # Log similarity
            scored.append((similarity, d, chunk))  # Store the score, document metadata, and chunk

    scored.sort(key=lambda x: x[0], reverse=True)  # Sort the chunks based on similarity
    return [{"id": d[1]['id'], "text": d[2]} for d in scored[:top_k]]  # Return the top-k most similar chunks with metadata

