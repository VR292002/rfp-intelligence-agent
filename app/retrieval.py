import chromadb
from sentence_transformers import SentenceTransformer

chroma_dir = "chroma_db"
chunk_collec = "rfp-chunks"

embedding_model = SentenceTransformer("BAAI/bge-small-en-v1.5")

chroma_client = chromadb.PersistentClient(path=chroma_dir)
collection = chroma_client.get_or_create_collection(name=chunk_collec)

def chunk_text(text, chunk_size= 800, overlap = 150):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap

    return chunks

def store_document_chunks(thread_id, text, filename):
    chunks = chunk_text(text)

    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for i, chunk in enumerate(chunks):
        chunk_id = f"{thread_id}-chunk-{i}"

        embedding = embedding_model.encode(chunk).tolist()

        ids.append(chunk_id)
        embeddings.append(embedding)
        documents.append(chunk)
        metadatas.append({
            "thread_id": thread_id,
            "filename": filename,
            "chunk_index": i
        })

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )

    return len(chunks)


def search_rfp(thread_id, question, top_k= 4):
    question_embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        where={"thread_id": thread_id}
    )

    matches = []

    for i in range(len(results["documents"][0])):
        matches.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return matches