import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


# =========================================
# 1. LOAD ENVIRONMENT VARIABLES
# =========================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found")

if not QDRANT_URL:
    raise ValueError("QDRANT_URL not found")

if not QDRANT_API_KEY:
    raise ValueError("QDRANT_API_KEY not found")


# =========================================
# 2. CREATE CLIENTS
# =========================================

groq_client = Groq(api_key=GROQ_API_KEY)

qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

print("Connected to Groq and Qdrant")


# =========================================
# 3. LOAD EMBEDDING MODEL
# =========================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded")


# =========================================
# 4. LOAD KNOWLEDGE
# =========================================

knowledge_file = Path(__file__).parent / "knowledge.txt"

text = knowledge_file.read_text(
    encoding="utf-8"
)

chunks = [
    chunk.strip()
    for chunk in text.split("\n\n")
    if chunk.strip()
]

print(f"Number of chunks: {len(chunks)}")


# =========================================
# 5. CREATE EMBEDDINGS
# =========================================

embeddings = embedding_model.encode(chunks)

print("Embeddings created")


# =========================================
# 6. CREATE / GET QDRANT COLLECTION
# =========================================

collection_name = "rag_knowledge"

vector_size = len(embeddings[0])

collections = qdrant_client.get_collections()

existing_collections = [
    collection.name
    for collection in collections.collections
]

if collection_name not in existing_collections:

    qdrant_client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE
        )
    )

    print("Collection created")

else:

    print("Collection already exists")


# =========================================
# 7. STORE EMBEDDINGS
# =========================================

points = []

for i, embedding in enumerate(embeddings):

    points.append(
        PointStruct(
            id=i,
            vector=embedding.tolist(),
            payload={
                "text": chunks[i]
            }
        )
    )


qdrant_client.upsert(
    collection_name=collection_name,
    points=points
)

print("Knowledge stored in Qdrant")


# =========================================
# 8. USER QUERY
# =========================================

query = "When did Dhoni win the 2011 World Cup?"

print(f"\nQuestion: {query}")


# =========================================
# 9. EMBED USER QUERY
# =========================================

query_embedding = embedding_model.encode(
    query
).tolist()


# =========================================
# 10. SEARCH QDRANT
# =========================================

search_results = qdrant_client.search(
    collection_name=collection_name,
    query_vector=query_embedding,
    limit=3
)

print("Relevant documents retrieved")


# =========================================
# 11. BUILD CONTEXT
# =========================================

context = "\n\n".join(
    result.payload["text"]
    for result in search_results
)


# =========================================
# 12. SEND CONTEXT TO GROQ
# =========================================

prompt = f"""
You are a RAG question-answering assistant.

Your task is to answer the user's question using the provided context.

IMPORTANT RULES:
1. Use the context as the primary source of truth.
2. If the answer is clearly present in the context, answer it directly.
3. Do not say "I do not know" when the answer is present in the context.
4. Do not add information that is not supported by the context.
5. Give a short and clear answer.

CONTEXT:
{context}

QUESTION:
{query}

Give a concise but complete answer:
"""


response = groq_client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ],
    temperature=0
)


# =========================================
# 13. FINAL ANSWER
# =========================================

answer = response.choices[0].message.content

print("\nFinal Answer:")
print("-" * 50)
print(answer)