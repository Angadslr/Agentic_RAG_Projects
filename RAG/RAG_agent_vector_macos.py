import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 
from sklearn.decomposition import PCA
from openai import OpenAI
from dotenv import load_dotenv
import chromadb
from pathlib import Path
import tiktoken
import uuid
from agents import Agent, function_tool, Runner


load_dotenv()

documents = [
    "The sky is blue and beautiful.",
    "Love this blue and beautiful sky!",
    "The quick brown fox jumps over the lazy dog",
    "A king's breadfast has sausages, ham, bacon, eggs, toast, and beans",
    "I love green eggs, ham, sausages and bacon!",
    "The brown fox is quick and the blue dog is lazy!",
    "The sky is very blue and the sky is very beautiful today",
    "The dog is lazy but the brown fox is quick!",
    "I dont like green eggs, ham, sausages and bacon!"
]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(documents)


vector_database = X.toarray()



cosine_similarities = cosine_similarity(X)


def cosine_similarity_search(query,
                             database,
                             vectorizer,
                             top_n=5):
    query_vec = vectorizer.transform([query]).toarray()
    similarities = cosine_similarity(query_vec, database)[0]
    top_indices = np.argsort(-similarities)[:top_n]
    return[(idx, similarities[idx]) for idx in top_indices]







client = OpenAI(base_url = "http://localhost:11434/v1",
                        api_key="ollama")


# CHAT MODEL NOT COMPATIBLE
# USE "qwen3-embedding:4b"

def get_embedding(text, model = "qwen3-embedding:4b"):
    text = text.replace("\n", " ")
    return client.embeddings.create(input=[text],
                model=model).data[0].embedding

embeddings = [get_embedding(doc) for doc in documents]

embeddings_array = np.array(embeddings)
print(embeddings_array.shape)


pca = PCA(n_components=3)
reduced_embeddings = pca.fit_transform(embeddings_array)






embeddings = [get_embedding(doc) for doc in documents]
ids = [f"id{i}" for i in range(len(documents))]

# chroma_client = chromadb.Client()
# collection = chroma_client.create_collection(
#     name="documents"
# )

# collection.add(
#     embeddings=embeddings,
#     documents=documents,
#     ids=ids
# )

def query_chromadb(query, top_n=2):
    query_embedding = get_embedding(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_n
    )
    if not results["documents"] or not results["distances"]:
        return []
    return [(id, score, text) for id, score, text in
            zip(results['ids'][0],
                results['distances'][0],
                results['documents'][0])]




# while True:
#     query = input("Enter a search query (or 'exit' to stop): ")
#     if query.lower() == 'exit':
#         break

#     top_n = int(input("How many top matches do you want to see? "))
#     search_results = query_chromadb(query, top_n)

#     print("Top Matched Documents:")
#     for id, score, text in search_results:
#         print(f"""
#         ID:{id} TEXT: {text} SCORE: {round(score, 2)}
#         """)

#     print("\n")




embeddings = [get_embedding(doc) for doc in documents]
ids = [f"id{i}" for i in range(len(documents))]

chroma_client = chromadb.Client()
collection = chroma_client.create_collection(
    name="documents"
)

collection.add(
    # embeddings = embeddings
    embeddings=np.array(embeddings, dtype=np.float32),
    documents=documents,
    ids=ids
)

def query_chromadb(query, top_n=2):
    query_embedding = get_embedding(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_n
    )
    if not results["documents"] or not results["distances"]:
        return []
    return [(id, score, text) for id, score, text in
            zip(results['ids'][0],
                results['distances'][0],
                results['documents'][0])]


script_text = (Path(__file__).resolve().parent / "sample_documents" / "back_to_the_future.txt").read_text(
    encoding="utf-8"
)


def simple_chunk(text, max_tokens=200):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    words, chunk, chunks = text.split(), [], []
    for w in words:
        if len(tokenizer.encode(" ".join(chunk + [w]))) > max_tokens:
            chunks.append(" ".join(chunk))
            chunk = [w]
        else:
            chunk.append(w)
    if chunk:
        chunks.append(" ".join(chunk))
    return chunks


docs = simple_chunk(script_text, max_tokens=200)

script_client = chromadb.PersistentClient(
    path=str(Path(__file__).resolve().parent / "chrome_script_store")
)
collection_name = "bttf_script"


try:
    collection = script_client.get_collection(collection_name)
except Exception:
    collection = script_client.create_collection(name=collection_name)

if collection.count() == 0:
    collection.add(ids=[str(uuid.uuid4()) for _ in docs], documents=docs)

@function_tool
def search_script(query: str, top_k: int = 3) -> str:
    res = collection.query(query_texts=[query], n_results=top_k)
    if res and "documents" in res and res["documents"] and res["documents"][0]:
        return "\n\n".join(res["documents"][0])
    return "No relevant documents found."


agent = Agent(
    name="Back to the Future Script Assistant",
    instructions=(
        "You answer questions about the movie *Back to the Future*.\n"
        "When needed, call the `search_script` tool to fetch passages, "
        "then cite or paraphrase them in your answer."
    ),
    tools=[search_script],
)



query = "Where does Doc tell Marty to meet him, and at what time?"
result = Runner.run_sync(agent, query)
print("\n--- ANSWER ---\n", result.final_output)

query = "What happens at 1:15AM"
result = Runner.run_sync(agent, query)
print("\n--- ANSWER ---\n", result.final_output)