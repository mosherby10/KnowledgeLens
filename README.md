# KnowledgeLens Lab 09

## Requirements

Python 3.10 or newer and the libraries listed in `requirements.txt` are required.

Create and activate a virtual environment, then install the libraries:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

On Windows, use `python` instead of `python3` and activate the environment with `.venv\Scripts\activate`.

The `docs` folder contains the seven full Markdown README guides for Labs 02–08 from `7ossam-amir/csai302-course`. To refresh these files from the repository, run:

```bash
python3 prepare_docs.py
```

Internet access is required only when refreshing the documents. The downloaded files are used by the application and the RAG evaluation.

## Run the application

Ask a question with exact search:

```bash
python3 main.py --question "Which page replacement policies are compared in Lab 2?" --method exact --k 5
```

Ask a question with HNSW:

```bash
python3 main.py --question "How does ARIES recover after a crash?" --method hnsw --k 5 --M 8 --ef 50
```

Show retrieval results and the complete prompt:

```bash
python3 main.py --question "How does MVCC preserve transaction snapshots?" --method exact --k 5 --diagnostic
```

Chunk size, overlap, similarity threshold, and question-term coverage can be changed:

```bash
python3 main.py --question "What is a buffer pool?" --chunk-size 100 --overlap 20 --min-similarity 0.03 --min-coverage 0.60
```

## Run the experiments

Run the vector search benchmark. It saves the measurements and one HNSW trace in `benchmark_results.json`:

```bash
python3 benchmark.py
```

Run the five RAG evaluation questions and comparisons:

```bash
python3 evaluate_rag.py
```

The RAG evaluation writes `rag_evaluation_results.json` with retrieved passages, scores, answers, citations, and evidence checks.

Run the tests:

```bash
python3 -m unittest test_search.py -v
```

## Implementation

The application uses scikit-learn's `TfidfVectorizer` for TF-IDF embeddings. Cosine similarity, exact k-nearest-neighbour search, the simplified HNSW graph, chunking, retrieval, prompt construction, extractive answer generation, and citation checks are implemented in the submitted Python files. HNSW uses NumPy and Python's `heapq`; it does not use FAISS or hnswlib.

The answer generator is offline and extractive. It selects sentences from retrieved passages and attaches the chunk identifier. It does not call a paid API or a language model.
