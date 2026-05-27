"""Danistay Pinecone arama testi."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(__file__))
from dotenv import load_dotenv
load_dotenv(override=True)
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
idx = pc.Index(host=os.getenv("PINECONE_HOST"))
model = SentenceTransformer("intfloat/multilingual-e5-large")

queries = ["transfer fiyatlandirmasi", "KDV iadesi", "vergi ziyai cezasi"]
for q in queries:
    vec = model.encode(q).tolist()
    res = idx.query(vector=vec, top_k=3, include_metadata=True, namespace="danistay")
    matches = res.get("matches", [])
    print(f"\nSorgu: {q} -> {len(matches)} sonuc")
    for m in matches:
        meta = m["metadata"]
        score = m.get("score", 0)
        print(f"  {score:.3f} | E:{meta.get('esas_no','')} K:{meta.get('karar_no','')} T:{meta.get('karar_tarihi','')}")
