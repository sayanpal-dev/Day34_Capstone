"""
Day 34: End-to-End RAG Capstone
Naive vs Advanced Retrieval
CPU-only | Local Models | No API Keys
"""

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import pipeline

# --------------------------------------------------
# 1. DOCUMENT CORPUS
# --------------------------------------------------

DOCS = [
    {
        "id": "D1",
        "title": "PTO & Leave Policy",
        "category": "hr",
        "text": (
            "Full-time employees accrue 1.5 paid time off days per month, "
            "for a total of 18 days per year. PTO requests must be submitted "
            "at least 5 business days in advance through the HR portal. "
            "Unused PTO up to 10 days may carry over into the next year."
        )
    },
    {
        "id": "D2",
        "title": "Remote Work Policy",
        "category": "hr",
        "text": (
            "Employees may work remotely up to 3 days per week with manager "
            "approval. Fully remote arrangements require director approval. "
            "Core collaboration hours are 10:00 to 15:00."
        )
    },
    {
        "id": "D3",
        "title": "Expense Reimbursement",
        "category": "finance",
        "text": (
            "Business expenses are reimbursed within 14 days of approval. "
            "Receipts are required for expenses over 25 dollars. "
            "Meals during travel are capped at 60 dollars per day. "
            "Claims must be filed within 30 days."
        )
    },
    {
        "id": "D4",
        "title": "Security & Device Policy",
        "category": "it",
        "text": (
            "All laptops require full-disk encryption and auto-lock after "
            "5 minutes. Passwords must contain at least 12 characters. "
            "Lost or stolen devices must be reported within 24 hours."
        )
    },
    {
        "id": "D5",
        "title": "Parental Leave",
        "category": "hr",
        "text": (
            "Primary caregivers receive 16 weeks of paid parental leave. "
            "Secondary caregivers receive 6 weeks. Employees become "
            "eligible after 6 months of continuous employment."
        )
    },
    {
        "id": "D6",
        "title": "Software Procurement",
        "category": "it",
        "text": (
            "Software purchases below 500 dollars require team lead approval. "
            "Purchases of 500 dollars or more require IT security review "
            "and finance approval. All software must be approved before installation."
        )
    },
    {
        "id": "D7",
        "title": "Health Benefits",
        "category": "hr",
        "text": (
            "The company covers 80 percent of employee medical insurance "
            "premiums and 60 percent for dependents. Open enrollment "
            "takes place every November."
        )
    }
]

# --------------------------------------------------
# 2. DOCUMENT CHUNKING
# --------------------------------------------------

def chunk_text(text, size=40, overlap=12):
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be smaller than chunk size")

    words = text.split()
    step = size - overlap

    return [
        " ".join(words[i:i + size])
        for i in range(0, len(words), step)
    ]


CHUNKS = []

for doc in DOCS:
    for i, text in enumerate(chunk_text(doc["text"])):
        CHUNKS.append({
            "chunk_id": f"{doc['id']}-{i}",
            "doc_id": doc["id"],
            "title": doc["title"],
            "category": doc["category"],
            "text": text
        })

print("Documents:", len(DOCS))
print("Chunks:", len(CHUNKS))

# --------------------------------------------------
# 3. EMBEDDINGS AND VECTOR INDEX
# --------------------------------------------------

embedder = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

chunk_embeddings = embedder.encode(
    [c["text"] for c in CHUNKS],
    normalize_embeddings=True,
    convert_to_numpy=True
)

def embed_query(query):
    return embedder.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )[0]

print("Vector index:", chunk_embeddings.shape)

# --------------------------------------------------
# 4. NAIVE RETRIEVAL
# --------------------------------------------------

def retrieve(query, k=4, category=None):
    indices = [
        i for i, c in enumerate(CHUNKS)
        if category is None or c["category"] == category
    ]

    if not indices:
        return []

    scores = chunk_embeddings[indices] @ embed_query(query)
    order = np.argsort(scores)[::-1][:k]

    return [
        {**CHUNKS[indices[i]], "score": float(scores[i])}
        for i in order
    ]

# --------------------------------------------------
# 5. GROUNDED ANSWER GENERATION
# --------------------------------------------------

generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    device=-1
)

def rag_answer(query, retriever=retrieve, k=4, category=None):
    contexts = retriever(query, k=k, category=category)

    if not contexts:
        return "I don't know.", []

    context_text = "\n".join(
        f"[{i+1}] {c['text']}"
        for i, c in enumerate(contexts)
    )

    prompt = (
        "Answer using only the provided context. "
        "If the answer is missing, say I don't know.\n"
        f"Context:\n{context_text}\n"
        f"Question: {query}\nAnswer:"
    )

    answer = generator(
        prompt,
        max_new_tokens=64,
        do_sample=False
    )[0]["generated_text"]

    return answer, contexts

# --------------------------------------------------
# 6. ADVANCED RETRIEVAL
# --------------------------------------------------

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    device="cpu"
)

def paraphrases(query):
    q = query.rstrip("?").strip()
    return [
        query,
        f"What is the policy on {q.lower()}?",
        f"Tell me about {q.lower()}."
    ]


def retrieve_advanced(query, k=4, pool=8, category=None):
    candidates = {}

    for q in paraphrases(query):
        for hit in retrieve(q, k=pool, category=category):
            candidates[hit["chunk_id"]] = hit

    candidates = list(candidates.values())

    if not candidates:
        return []

    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs)

    order = np.argsort(scores)[::-1][:k]

    return [
        {**candidates[i], "rerank_score": float(scores[i])}
        for i in order
    ]

# --------------------------------------------------
# 7. EVALUATION
# --------------------------------------------------

GOLD = [
    ("How many PTO days do I get per year?", "D1", "hr",
     "18 paid time off days per year"),

    ("How many days a week can I work remotely?", "D2", "hr",
     "Up to 3 days per week with manager approval"),

    ("What is the daily meal limit when I travel?", "D3", "finance",
     "60 dollars per day"),

    ("How long do I have to report a lost laptop?", "D4", "it",
     "Within 24 hours"),

    ("How much paid parental leave is available?", "D5", "hr",
     "16 weeks for primary caregivers"),

    ("What percentage of medical premiums is covered?", "D7", "hr",
     "80 percent")
]


def cosine(a, b):
    return float(np.dot(a, b))


def evaluate(retriever, name, use_category=False):
    recalls, groundedness, relevance = [], [], []

    for question, doc_id, category, reference in GOLD:
        cat = category if use_category else None

        answer, contexts = rag_answer(
            question,
            retriever=retriever,
            category=cat
        )

        recalls.append(
            float(any(c["doc_id"] == doc_id for c in contexts))
        )

        answer_emb = embed_query(answer)
        ref_emb = embed_query(reference)

        context_scores = [
            cosine(answer_emb, embed_query(c["text"]))
            for c in contexts
        ]

        groundedness.append(
            max(context_scores, default=0.0)
        )

        relevance.append(cosine(answer_emb, ref_emb))

    scores = (
        np.mean(recalls),
        np.mean(groundedness),
        np.mean(relevance)
    )

    print(
        f"{name}: Recall@4={scores.2f}, "
        f"Groundedness={scores.2f}, "
        f"Relevance={scores.2f}"
    )

    return scores


if __name__ == "__main__":

    question = "How many PTO days do I get per year?"

    answer, sources = rag_answer(question)

    print("\nQuestion:", question)
    print("Answer:", answer)
    print("Sources:", [s["doc_id"] for s in sources])

    naive_scores = evaluate(
        retrieve,
        "Naive RAG"
    )

    advanced_scores = evaluate(
        retrieve_advanced,
        "Advanced RAG",
        use_category=True
    )

    # --------------------------------------------------
    # 8. COMPARATIVE ANALYSIS
    # --------------------------------------------------

    print("\nDAY 34 CAPSTONE RESULTS")
    print("-" * 45)

    metrics = ["Recall@4", "Groundedness", "Relevance"]

    for i, metric in enumerate(metrics):
        difference = advanced_scores[i] - naive_scores[i]

        print(
            f"{metric}: "
            f"Naive={naive_scores.3f}, "
            f"Advanced={advanced_scores.3f}, "
            f"Difference={difference:+.3f}"
        )

    print("\nAnalysis:")
    print(
        "Advanced RAG combines metadata filtering, "
        "multi-query retrieval and cross-encoder reranking."
    )
    print(
        "These techniques can improve retrieval precision "
        "and answer quality compared with naive similarity search."
    )
    print(
        "The measured differences above determine whether "
        "those improvements occurred on this evaluation set."
    )
