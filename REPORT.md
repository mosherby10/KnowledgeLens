# Lab 09 Report — KnowledgeLens

## Design

The document collection contains the seven Markdown README guides for Labs 02 through 08 from the CSAI302 course repository. Each chunk stores a unique identifier, source path, section heading, and text. The default chunk configuration is 100 words with 20 words of overlap. The second configuration used in the experiment is 200 words with 40 words of overlap.

Scikit-learn `TfidfVectorizer` creates the document and query vectors. The same fitted vectorizer transforms both. NumPy calculates cosine similarity and exact k-nearest-neighbour results. The HNSW graph is implemented in `vector_search.py`. Each vector receives a seeded random maximum level, and every vector is stored at layer 0. Construction connects each new vector to up to M nearest earlier vectors in each available layer. Search greedily moves through upper layers and explores layer 0 with a visited set and a priority queue.

The RAG pipeline retrieves the highest-ranked chunks, constructs a numbered evidence prompt, and uses an offline extractive method to select sentences from the retrieved text. Each selected sentence has the identifier of the chunk it came from. The evidence rule checks minimum similarity, question-term coverage, and whether an answer sentence can be extracted. If the evidence is insufficient, the system abstains. The diagnostic option prints the search method, ranked results, and complete prompt before answer generation.

## Vector search benchmark

The experiment uses 1,000 normalized vectors with 32 dimensions and 10 normalized query vectors. NumPy's random generator uses seed 42. The value of M is 8 and k is 10. Mean query time is the average over the 10 queries; HNSW construction time is not included. The measurements below are from the local MacBook run.

| Method | ef | Mean recall@10 | Mean query time (ms) |
|---|---:|---:|---:|
| Exact | — | 1.0000 | 0.1555 |
| HNSW | 10 | 0.6800 | 3.6432 |
| HNSW | 50 | 0.9900 | 9.6978 |

Increasing ef from 10 to 50 improved mean recall@10 from 0.68 to 0.99 because the search explored more candidates. It also increased mean query time from 3.6432 ms to 9.6978 ms. Exact search was faster in this experiment because the collection contains only 1,000 vectors and the simplified HNSW implementation has Python traversal overhead. These measurements show the recall and exploration trade-off for this test size; they do not show that HNSW is always slower on larger collections.

### HNSW query trace

The trace is from the first generated query using ef=50.

- Entry point: `235`
- Layer 3: start `235`, finish `235`, no move
- Layer 2: move from `235` to `443`
- Layer 1: start `443`, finish `443`, no move
- Layer 0: 437 nodes were visited
- Final candidate IDs: `998, 870, 120, 818, 457, 983, 214, 268, 804, 443`
- Returned IDs: `998, 870, 120, 818, 457, 983, 214, 268, 804, 443`

## RAG evaluation

The five questions and their expected source paths were defined in `rag_questions.json` before running the evaluation. The default evaluation uses TF-IDF, exact search, 100-word chunks, 20-word overlap, k=5, a minimum similarity of 0.03, and minimum question-term coverage of 0.60.

| ID | Question type | Expected source(s) | Retrieved source paths and scores | Citations | Evaluation |
|---|---|---|---|---|---|
| Q1 | Direct factual | `lab02/README.md` | Lab 2: 0.163239, 0.144971; Lab 8: 0.125992, 0.105321; Lab 4: 0.112388 | `chunk_0001` | Supported |
| Q2 | Paraphrased | `lab04/README.md` | Lab 4: 0.292181, 0.264796, 0.159871, 0.158925; Lab 6: 0.136854 | `chunk_0057`, `chunk_0031` | Supported |
| Q3 | Requires two passages | `lab07/README.md`, `lab08/README.md` | Lab 8: 0.253026, 0.204078; Lab 7: 0.236036, 0.221577, 0.200786 | `chunk_0143`, `chunk_0112` | Citations and source check passed; answer is incomplete |
| Q4 | Unrelated | Unsupported | No passages returned | None | Correctly abstained |
| Q5 | Misleading unsupported premise | Unsupported | Lab 6: 0.248559, 0.163073; Lab 4: 0.182556; Lab 7: 0.163997; Lab 3: 0.162381 | None | Correctly abstained |

Q1 answer: The retrieved Lab 2 passage identifies the page replacement policies as LRU, Clock, LRU-K (K=2), and 2Q. The answer cites `chunk_0001`.

Q2 answer: The R-tree supports two-dimensional window queries and k-nearest-neighbour searches. The retrieved answer also describes its role and implementation. It cites `chunk_0057` and `chunk_0031`.

Q3 answer returned by the application: “They pay for that freedom with a log that can redo committed work and undo uncommitted work.” [chunk_0143] “In the reference simulator, each committed Version contains an integer value, a commit sequence, and the transaction that wrote it.” [chunk_0112]

The Q3 automated source check passed because both expected source paths were cited and the extracted sentences occur in the retrieved chunks. However, the answer does not explicitly state the snapshot visibility rule: a read returns the latest committed version whose sequence is less than or equal to the transaction's saved snapshot, after checking the transaction's own pending writes. Therefore, Q3 is only partially complete even though its citations are valid. This is a limitation of the current extractive answer selection and of the automated support check, which validates citations and source coverage but does not verify that every part of a multi-part question has been answered.

Q4 returned `Insufficient evidence to answer the question.` No passages or citations were returned.

Q5 retrieved passages from several labs, but none supported the premise that Lab 4 uses a FAISS index or vector database. The application returned `Insufficient evidence to answer the question.` without citations because the retrieved passages did not meet the question-term coverage rule. This is a correct abstention, not a failed test. In the JSON results, `supported_by_source_text` is false for Q4 and Q5 because they are intentionally unsupported questions; `abstention_correct` is true for both.

The evidence check for answerable questions verifies that each citation refers to a retrieved chunk, the cited sentence occurs in that chunk's text, and all expected source paths are represented. For unsupported questions, the evaluation checks whether the system abstained without citations. These checks establish source traceability, but they do not guarantee that a multi-part answer is complete, as shown by Q3.

## k comparison

The direct factual Q1 question was run with k=2 and k=5 using the same embedding model, exact search method, and 100/20 chunk configuration.

| k | Retrieved sources | Scores | Answer supported |
|---:|---|---|---|
| 2 | Lab 2, Lab 2 | 0.163239, 0.144971 | Yes |
| 5 | Lab 2, Lab 2, Lab 8, Lab 4, Lab 8 | 0.163239, 0.144971, 0.125992, 0.112388, 0.105321 | Yes |

The answer and citation did not change when k increased. The extra three results came from Labs 8 and 4 rather than the expected Lab 2 source. This shows that retrieving more chunks can add unrelated passages as well as evidence.

## Chunk-size comparison

The same Q1 question was run with exact search, k=5, and the same TF-IDF model for both chunk configurations.

| Chunk size / overlap | Number of chunks | Retrieved sources | Top five scores | Answer supported |
|---|---:|---|---|---|
| 100 / 20 | 181 | Lab 2, Lab 2, Lab 8, Lab 4, Lab 8 | 0.163239, 0.144971, 0.125992, 0.112388, 0.105321 | Yes |
| 200 / 40 | 113 | Lab 2, Lab 2, Lab 8, Lab 4, Lab 8 | 0.146322, 0.131853, 0.114312, 0.109251, 0.095866 | Yes |

The larger chunks produced fewer chunks (113 instead of 181) and lower top-five similarity scores for this question. The retrieved source order and extracted answer remained the same. Chunk size changes how much surrounding text is represented by each vector and can change similarity scores and ranking.

## Failure and limitations

The Q1 retrieval with k=5 included passages from Labs 8 and 4 even though the expected source was Lab 2. The extractive answer remained supported because it selected the relevant Lab 2 passage, but the extra passages demonstrate retrieval noise. The k comparison shows that increasing k does not guarantee a better answer.

Q3 revealed a generation limitation. Its citations resolved to retrieved chunks from both expected sources, but the selected Lab 7 sentence described version metadata rather than the exact snapshot visibility rule requested. The automated support check did not detect this missing part of the answer. A stronger evaluation should check answer completeness against the required facts, not only citation validity and expected source coverage.

TF-IDF is based on word overlap, so a question using vocabulary very different from the source may retrieve poorly even when its meaning is related. The answer generator is extractive and cannot create a detailed explanation that is not written in the retrieved passages. The HNSW implementation is a simplified teaching version without production-level neighbour pruning, persistence, or advanced construction heuristics. Its query time is affected by Python overhead and the small benchmark size.
