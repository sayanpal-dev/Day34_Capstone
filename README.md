# Day 34: End-to-End RAG Capstone

## Project Overview

This capstone implements a complete Retrieval-Augmented Generation
(RAG) pipeline using open-source models on CPU.

The project compares naive retrieval with advanced retrieval
techniques to evaluate improvements in retrieval quality,
groundedness, and answer relevance.

## Objectives

- Build an end-to-end RAG pipeline.
- Implement document chunking with overlap.
- Generate embeddings using Sentence Transformers.
- Build a lightweight NumPy vector index.
- Implement cosine similarity retrieval.
- Generate grounded answers using FLAN-T5.
- Apply metadata filtering.
- Implement multi-query retrieval.
- Improve retrieval using cross-encoder reranking.
- Compare naive and advanced RAG pipelines.

## Architecture

### Offline Indexing

Documents → Chunking → Embeddings → Vector Index

### Online Query Processing

User Query → Query Embedding → Similarity Search
→ Retrieved Context → LLM → Grounded Answer

### Advanced Retrieval

User Query → Query Expansion → Metadata Filtering
→ Candidate Retrieval → Cross-Encoder Reranking
→ Context → LLM → Answer

## Technologies

- Python
- NumPy
- Sentence Transformers
- Hugging Face Transformers
- PyTorch
- FLAN-T5
- Cross-Encoder
- Cosine Similarity

## Models

Embedding Model:
sentence-transformers/all-MiniLM-L6-v2

Generation Model:
google/flan-t5-base

Reranking Model:
cross-encoder/ms-marco-MiniLM-L6-v2

## Implementation

### Step 1: Document Chunking

Seven sample company policy documents are divided into
overlapping text chunks.

Each chunk maintains document metadata.

### Step 2: Vector Indexing

Text chunks are converted into normalized 384-dimensional
embeddings using MiniLM.

NumPy stores the embeddings for similarity search.

### Step 3: Naive Retrieval

The baseline retriever selects the top-k chunks using
cosine similarity.

### Step 4: Answer Generation

FLAN-T5 generates answers using retrieved context.

The prompt instructs the model not to answer using
unsupported information.

### Step 5: Metadata Filtering

Documents are filtered by category before retrieval.

Supported categories:

- HR
- IT
- Finance

### Step 6: Advanced Retrieval

Advanced retrieval combines:

1. Multi-query expansion
2. Metadata filtering
3. Cross-encoder reranking

### Step 7: Evaluation

Both pipelines are evaluated using six questions.

Metrics:

- Recall@4
- Groundedness proxy
- Answer relevance

Groundedness is approximated using embedding similarity
between generated answers and retrieved chunks.

This is a proxy metric, not a definitive hallucination detector.

### Step 8: Comparative Analysis

The project compares naive and advanced retrieval using
the evaluation metrics.

Actual results are printed when the script runs.

The advanced retriever may improve retrieval precision,
although improvements are not guaranteed for every question.

## Installation

```bash
pip install numpy torch transformers sentence-transformers scikit-learn
```

## Execution

```bash
python day34_capstone.py
```

The first execution downloads the required models.

Subsequent executions can reuse locally cached models.

## Expected Output

The program displays:

- Number of documents and chunks
- Vector embedding dimensions
- Sample question and generated answer
- Retrieved document IDs
- Naive RAG evaluation metrics
- Advanced RAG evaluation metrics
- Metric differences

## Conclusion

Day 34 demonstrates an end-to-end RAG system with
document indexing, semantic retrieval, grounded generation,
advanced retrieval and evaluation.

The capstone highlights how retrieval quality affects
the information available to the language model.

It also demonstrates the trade-off between lightweight
similarity search and more computationally expensive
cross-encoder reranking.
