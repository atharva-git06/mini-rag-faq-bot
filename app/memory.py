import json, os, redis
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
r = redis.from_url(REDIS_URL, decode_responses=True)
def push_message(session_id, role, content): r.rpush(f"chat:{session_id}", json.dumps({"role": role, "content": content}))
def get_history(session_id, limit=20): return [json.loads(x) for x in r.lrange(f"chat:{session_id}", -limit, -1)]
def cache_embedding(doc_id, vector): r.set(f"emb:{doc_id}", json.dumps(vector))
def get_embedding(doc_id): raw = r.get(f"emb:{doc_id}"); return json.loads(raw) if raw else None
