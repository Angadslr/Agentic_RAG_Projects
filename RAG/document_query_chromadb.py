import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 
from sklearn.decomposition import PCA
from openai import OpenAI
from dotenv import load_dotenv
import chromadb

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

"""
print(f"FOR ALL OF THE DOCUMENTS \n\n {cosine_similarities} ")

while True:
    selected_document_index = input(f"Enter a document number (0-{len(documents)-1}) or 'exit' to quit: ").strip()

    if selected_document_index.lower == 'exit':
        break

    if not selected_document_index.isdigit() or not 0 <= int(selected_document_index) < len(documents):
        print("Invalid input. Please enter a valid document number.")
        continue

    selected_document_index = int(selected_document_index)

    selected_document_similarities = cosine_similarities[selected_document_index]

    #print(selected_document_index)
    #print(f"{cosine_similarities} for the index")
    # Truncate long document texts for x-axis labels
    x_axis_labels = [doc[:50] + "..." if len(doc) > 50 else doc for doc in documents]

    # Plotting the cosine similarity
    fig = go.Figure([go.Bar(x=x_axis_labels, 
                            y=selected_document_similarities)])

    fig.update_layout(title=f"Cosine Similarities of '{documents[selected_document_index][:50] + '...' if len(documents[selected_document_index]) > 50 else documents[selected_document_index]}' with Others",
                      xaxis_title="Document",
                      yaxis_title="Cosine Similarity",
                      xaxis={'tickangle': 45})  # Rotate x-axis labels for better readability

    fig.show()


    """

def cosine_similarity_search(query,
                             database,
                             vectorizer,
                             top_n=5):
    query_vec = vectorizer.transform([query]).toarray()
    similarities = cosine_similarity(query_vec, database)[0]
    top_indices = np.argsort(-similarities)[:top_n]
    return[(idx, similarities[idx]) for idx in top_indices]

# while True:
#     query = input("Enter a search query (or 'exit' to stop)")
#     if query.lower() == 'exit':
#         break
#     top_n = int(input("How many top matches do you want to see? "))
#     search_results = cosine_similarity_search(query,
#                                               vector_database,
#                                               vectorizer,
#                                               top_n)


    """print("Top Matched Documents:")
    for idx, score in search_results:
        print(f"- {documents[idx]} (Score: {score: .4f})")
    print("\n")"""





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

chroma_client = chromadb.Client()
collection = chroma_client.create_collection(
    name="documents"
)

collection.add(
    embeddings=embeddings,
    documents=documents,
    ids=ids
)

def query_chromadb(query, top_n=2):
    query_embedding = get_embedding(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_n
    )
    return [(id, score, text) for id, score, text in
            zip(results['ids'][0],
                results['distances'][0],
                results['documents'][0])]




while True:
    query = input("Enter a search query (or 'exit' to stop): ")
    if query.lower() == 'exit':
        break

    top_n = int(input("How many top matches do you want to see? "))
    search_results = query_chromadb(query, top_n)

    print("Top Matched Documents:")
    for id, score, text in search_results:
        print(f"""
        ID:{id} TEXT: {text} SCORE: {round(score, 2)}
        """)

    print("\n")




embeddings = [get_embedding(doc) for doc in documents]
ids = [f"id{i}" for i in range(len(documents))]

chroma_client = chromadb.Client()
collection = chroma_client.create_collection(
    name="documents"
)

collection.add(
    embeddings=embeddings,
    documents=documents,
    ids=ids
)

def query_chromadb(query, top_n=2):
    query_embedding = get_embedding(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_n
    )
    return [(id, score, text) for id, score, text in
            zip(results['ids'][0],
                results['distances'][0],
                results['documents'][0])]




while True:
    query = input("Enter a search query (or 'exit' to stop): ")
    if query.lower() == 'exit':
        break

    top_n = int(input("How many top matches do you want to see? "))
    search_results = query_chromadb(query, top_n)

    print("Top Matched Documents:")
    for id, score, text in search_results:
        print(f"""
        ID:{id} TEXT: {text} SCORE: {round(score, 2)}
        """)

    print("\n")