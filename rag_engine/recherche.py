import os
from sklearn.feature_extraction.text import TfidfVectorizer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

from rag_engine.documents import DOCUMENTS

NOM = "esc_guidelines"

# embeddings tf-idf (on pourra passer a sentence-transformers plus tard)
vectoriseur = TfidfVectorizer(strip_accents="unicode", lowercase=True)
matrice = vectoriseur.fit_transform([d["texte"] for d in DOCUMENTS]).toarray()

# si VECTOR_DB_URL existe (docker) on utilise le conteneur qdrant
url = os.environ.get("VECTOR_DB_URL")
def creer_client():
    if url:
        try:
            c = QdrantClient(url=url, timeout=5)
            c.get_collections()
            return c
        except Exception:
            print("qdrant indisponible, mode memoire")
    return QdrantClient(":memory:")


client = creer_client()


def indexer():
    if client.collection_exists(NOM):
        client.delete_collection(NOM)
    client.create_collection(
        collection_name=NOM,
        vectors_config=VectorParams(size=matrice.shape[1], distance=Distance.COSINE),
    )
    points = [
        PointStruct(id=i, vector=matrice[i].tolist(), payload=DOCUMENTS[i])
        for i in range(len(DOCUMENTS))
    ]
    client.upsert(collection_name=NOM, points=points)


def chercher(question, k=3):
    vecteur = vectoriseur.transform([question]).toarray()[0].tolist()
    res = client.query_points(collection_name=NOM, query=vecteur, limit=k).points
    return [{"source": p.payload["source"], "texte": p.payload["texte"],
             "score": round(p.score, 3)} for p in res]


indexer()

