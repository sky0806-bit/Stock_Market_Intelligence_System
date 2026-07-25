import pandas as pd
import chromadb
import cohere

from sentence_transformers import SentenceTransformer

# ==========================
# Cohere
# ==========================

co = cohere.Client("YOUR_COHERE_API_KEY")

# ==========================
# Load Embedding Model
# ==========================

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ==========================
# Load News
# ==========================

news_df = pd.read_csv("data/cleaned/all_news_cleaned.csv")

documents = (
    news_df["Title"] +
    ". " +
    news_df["Description"]
).tolist()

ids = [str(i) for i in range(len(documents))]

# ==========================
# Load ChromaDB
# ==========================

client = chromadb.Client()

collection = client.get_or_create_collection(
    name="financial_news"
)

# Load only once
if collection.count() == 0:

    embeddings = embedding_model.encode(
        documents,
        convert_to_numpy=True
    )

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist()
    )

# ==========================
# Search Function
# ==========================

def search_news(query, top_k=3):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k
    )

    return results

# ==========================
# Ask RAG
# ==========================

def ask_rag(question):

    results = search_news(question)

    context = "\n\n".join(results["documents"][0])

    prompt = f"""
You are a financial assistant.

Use ONLY the information below.

Context:
{context}

Question:
{question}

Answer:
"""

    response = co.chat(
        model="c4ai-aya-expanse-32b",
        message=prompt
    )

    return response.text