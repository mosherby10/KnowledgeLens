import json
import time
from pathlib import Path

import numpy as np

from vector_search import HNSWIndex, exact_search


def normalized_random_vectors(rng, count, dimensions):
    vectors = rng.normal(size=(count, dimensions))
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / lengths


def mean_query_time(search_function, queries):
    times = []
    results = []

    for query in queries:
        start = time.perf_counter()
        result = search_function(query)
        times.append(time.perf_counter() - start)
        results.append(result)

    return float(np.mean(times)), results


def recall_at_k(approximate, exact, k):
    recalls = []

    for approx_result, exact_result in zip(approximate, exact):
        exact_ids = {index for index, score in exact_result[:k]}
        approx_ids = {index for index, score in approx_result[:k]}
        recalls.append(len(exact_ids.intersection(approx_ids)) / k)

    return float(np.mean(recalls))


def run_benchmark():
    rng = np.random.default_rng(42)
    vectors = normalized_random_vectors(rng, 1000, 32)
    queries = normalized_random_vectors(rng, 10, 32)
    k = 10
    M = 8

    exact_time, exact_results = mean_query_time(
        lambda query: exact_search(query, vectors, k),
        queries
    )

    index = HNSWIndex(vectors, M=M, seed=42)
    measurements = [{
        "method": "Exact",
        "ef": None,
        "recall_at_10": 1.0,
        "mean_query_time_ms": exact_time * 1000
    }]
    print("Vectors:", len(vectors))
    print("Dimensions:", vectors.shape[1])
    print("Queries:", len(queries))
    print("k:", k)
    print("M:", M)
    print()
    print(f"{'Method':<14}{'ef':<8}{'Recall@10':<14}{'Mean query time (ms)':<22}")
    print(f"{'Exact':<14}{'-':<8}{1.0:<14.4f}{exact_time * 1000:<22.4f}")

    for ef in [10, 50]:
        query_time, results = mean_query_time(
            lambda query: index.search(query, k=k, ef=ef),
            queries
        )
        recall = recall_at_k(results, exact_results, k)
        measurements.append({
            "method": "HNSW",
            "ef": ef,
            "recall_at_10": recall,
            "mean_query_time_ms": query_time * 1000
        })
        print(f"{'HNSW':<14}{ef:<8}{recall:<14.4f}{query_time * 1000:<22.4f}")

    trace_results, trace = index.search(queries[0], k=k, ef=50, return_trace=True)
    print()
    print("HNSW query trace")
    print("Entry point:", trace["entry_point"])
    print("Layer transitions:")
    for transition in trace["layer_transitions"]:
        print(transition)
    print("Final candidate identifiers:", trace["layer0_candidates"])
    print("Returned identifiers:", [index for index, score in trace_results])

    output = {
        "seed": 42,
        "vector_count": len(vectors),
        "dimensions": vectors.shape[1],
        "query_count": len(queries),
        "k": k,
        "M": M,
        "measurements": measurements,
        "trace": trace,
        "trace_returned_ids": [index for index, score in trace_results]
    }
    (Path(__file__).parent / "benchmark_results.json").write_text(
        json.dumps(output, indent=2),
        encoding="utf-8"
    )
    print("Saved: benchmark_results.json")


if __name__ == "__main__":
    run_benchmark()
