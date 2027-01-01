
import re
import unicodedata
import numpy as np

from collections import defaultdict
from rank_bm25 import BM25Okapi

from store import get_collection
from embed import get_embedding_model


collection = get_collection()

DEFAULT_TOP_K = 3
CANDIDATE_K = 20
RRF_K = 60
MIN_SIMILARITY = 0.40

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "of", "to", "in", "on",
    "at", "for", "with", "and", "or", "by", "from",
    "as", "it", "its", "this", "that", "these",
    "those", "what", "which", "who", "whom",
    "when", "where", "why", "how", "does", "do",
    "did", "can", "could", "would", "should",
    "explain", "describe", "define", "discuss",
    "tell", "me", "about", "please"
}


def tokenize(text):

    text = unicodedata.normalize(
        "NFKC", text
    ).lower()

    tokens = re.findall(r"\b\w+\b", text)

    return [
        token for token in tokens
        if token not in STOP_WORDS
    ]


def semantic_search(question, candidate_k):

    model = get_embedding_model()

    query_embedding = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    return collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )


def keyword_search(question, records, candidate_k):

    documents = records["documents"]

    if not documents:
        return []

    tokenized_documents = [
        tokenize(text)
        for text in documents
    ]

    query_tokens = tokenize(question)

    if not query_tokens:
        return []

    if not any(tokenized_documents):
        return []

    bm25 = BM25Okapi(tokenized_documents)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = np.argsort(scores)[::-1]

    results = []

    for index in ranked_indices:

        if scores[index] <= 0:
            continue

        results.append({
            "id": records["ids"][index],
            "document": documents[index],
            "metadata": records["metadatas"][index],
            "bm25_score": float(scores[index])
        })

        if len(results) >= candidate_k:
            break

    return results


def reciprocal_rank_fusion(
    semantic_results,
    keyword_results
):

    fused_scores = defaultdict(float)
    candidates = {}

    # Semantic search results
    for rank, doc_id in enumerate(
        semantic_results["ids"][0],
        start=1
    ):

        index = rank - 1

        fused_scores[doc_id] += (
            1 / (RRF_K + rank)
        )

        candidates[doc_id] = {
            "id": doc_id,
            "document":
                semantic_results["documents"][0][index],
            "metadata":
                semantic_results["metadatas"][0][index],
            "distance":
                semantic_results["distances"][0][index],
            "semantic_rank": rank,
            "keyword_rank": None,
            "bm25_score": None
        }

    # BM25 search results
    for rank, result in enumerate(
        keyword_results,
        start=1
    ):

        doc_id = result["id"]

        fused_scores[doc_id] += (
            1 / (RRF_K + rank)
        )

        if doc_id not in candidates:

            candidates[doc_id] = {
                "id": doc_id,
                "document": result["document"],
                "metadata": result["metadata"],
                "distance": None,
                "semantic_rank": None,
                "keyword_rank": rank,
                "bm25_score": result["bm25_score"]
            }

        else:

            candidates[doc_id]["keyword_rank"] = rank

            candidates[doc_id]["bm25_score"] = (
                result["bm25_score"]
            )

    ranked_ids = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    ranked_results = []

    for doc_id in ranked_ids:

        result = candidates[doc_id]

        result["rrf_score"] = fused_scores[doc_id]

        ranked_results.append(result)

    return ranked_results


def filter_relevant_results(
    question,
    ranked_results,
    min_similarity=MIN_SIMILARITY
):

    if not ranked_results:
        return []

    model = get_embedding_model()

    query_embedding = model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    candidate_ids = [
        item["id"]
        for item in ranked_results
    ]

    records = collection.get(
        ids=candidate_ids,
        include=["embeddings"]
    )

    embedding_map = {
        doc_id: np.asarray(embedding)
        for doc_id, embedding in zip(
            records["ids"],
            records["embeddings"]
        )
    }

    relevant_results = []

    for item in ranked_results:

        embedding = embedding_map.get(
            item["id"]
        )

        if embedding is None:
            continue

        similarity = float(
            np.dot(query_embedding, embedding)
        )

        similarity = float(
            np.clip(similarity, -1.0, 1.0)
        )

        item["similarity"] = similarity

        # Squared L2 distance for normalized vectors
        item["distance"] = 2 * (1 - similarity)

        if similarity >= min_similarity:

            relevant_results.append(item)

    return relevant_results


def search_notes(
    question,
    top_k=DEFAULT_TOP_K,
    verbose=True
):

    question = question.strip()

    if not question:

        if verbose:
            print("Please enter a question.")

        return None

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    total_chunks = collection.count()

    if total_chunks == 0:

        if verbose:
            print("Database is empty.")

        return None

    candidate_k = min(
        max(CANDIDATE_K, top_k),
        total_chunks
    )

    # Fetch current database contents
    records = collection.get(
        include=[
            "documents",
            "metadatas"
        ]
    )

    # Semantic retrieval
    semantic_results = semantic_search(
        question,
        candidate_k
    )

    # BM25 retrieval
    keyword_results = keyword_search(
        question,
        records,
        candidate_k
    )

    # Combine rankings
    ranked_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )

    # Relevance filtering
    relevant_results = filter_relevant_results(
        question,
        ranked_results
    )

    if verbose:

        print("\nQuestion:", question)

        print("Search method: Hybrid Retrieval")

        print(
            "Semantic candidates:",
            len(semantic_results["ids"][0])
        )

        print(
            "Keyword candidates:",
            len(keyword_results)
        )

        print(
            "Total hybrid candidates:",
            len(ranked_results)
        )

        print(
            "Relevant candidates:",
            len(relevant_results)
        )

        print(
            "Rejected candidates:",
            len(ranked_results) - len(relevant_results)
        )

        print(
            "Minimum similarity:",
            MIN_SIMILARITY
        )

    # Reject unrelated questions
    if not relevant_results:

        if verbose:
            print("No relevant information found.")

        return None

    selected = relevant_results[:top_k]

    # Preserve compatibility with ask.py
    results = {
        "ids": [[
            item["id"]
            for item in selected
        ]],

        "documents": [[
            item["document"]
            for item in selected
        ]],

        "metadatas": [[
            item["metadata"]
            for item in selected
        ]],

        "distances": [[
            item["distance"]
            for item in selected
        ]],

        "rrf_scores": [[
            item["rrf_score"]
            for item in selected
        ]],

        "bm25_scores": [[
            item["bm25_score"]
            for item in selected
        ]],

        "similarities": [[
            item["similarity"]
            for item in selected
        ]]
    }

    if verbose:

        for rank, item in enumerate(
            selected,
            start=1
        ):

            print("=" * 60)

            print("Result:", rank)

            print(
                "Filename:",
                item["metadata"]["filename"]
            )

            print(
                "Page:",
                item["metadata"]["page"]
            )

            print(
                "Semantic rank:",
                item["semantic_rank"]
            )

            print(
                "Keyword rank:",
                item["keyword_rank"]
            )

            print(
                "Semantic distance:",
                round(item["distance"], 4)
            )

            bm25_score = item["bm25_score"]

            print(
                "BM25 score:",
                round(bm25_score, 4)
                if bm25_score is not None
                else "N/A"
            )

            print(
                "RRF score:",
                round(item["rrf_score"], 6)
            )

            print(
                "Cosine similarity:",
                round(item["similarity"], 4)
            )

            print("Text:")
            print(item["document"])

        print("=" * 60)

    return results


if __name__ == "__main__":

    print("College Notes Hybrid Search")

    print("Stored chunks:", collection.count())

    print(
        "Search method: Semantic + BM25 + RRF"
    )

    print(
        "Minimum similarity:", MIN_SIMILARITY
    )

    print(
        "Type 'exit', 'stop' or 'quit' to close."
    )

    while True:

        question = input(
            "\nEnter your question: "
        ).strip()

        if question.lower() in [
            "exit", "stop", "quit"
        ]:

            print("Search closed.")
            break

        if not question:

            print("Please enter a question.")
            continue

        search_notes(question)
