import argparse
from pathlib import Path

from rag import RAGEngine, build_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", type=str)
    parser.add_argument("--method", choices=["exact", "hnsw"], default="exact")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--diagnostic", "--debug", action="store_true", dest="diagnostic")
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--min-similarity", type=float, default=0.03)
    parser.add_argument("--min-coverage", type=float, default=0.60)
    parser.add_argument("--M", type=int, default=8)
    parser.add_argument("--ef", type=int, default=50)
    args = parser.parse_args()

    question = args.question or input("Question: ").strip()
    if not question:
        print("Please enter a question.")
        return

    docs_dir = Path(__file__).parent / "docs"
    engine = RAGEngine(
        docs_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        method=args.method,
        M=args.M,
        ef=args.ef,
        min_similarity=args.min_similarity,
        min_coverage=args.min_coverage
    )

    if args.diagnostic:
        retrieved, trace = engine.retrieve(question, k=args.k, return_trace=True)
    else:
        retrieved = engine.retrieve(question, k=args.k)
        trace = None

    prompt = build_prompt(question, retrieved)

    if args.diagnostic:
        print("Search method:", args.method)
        print("Ranked results:")
        for item in retrieved:
            print(item["chunk_id"], item["source_path"], f"{item['score']:.4f}")
        if trace is not None:
            print("HNSW trace:", trace)
        print("Constructed prompt:")
        print(prompt)

    answer = engine.answer(question, retrieved)

    print("Generated answer:")
    print(answer["answer"])
    print("Source references:")
    if answer["citations"]:
        for chunk_id in answer["citations"]:
            item = next(x for x in retrieved if x["chunk_id"] == chunk_id)
            print(chunk_id, item["source_path"])
    else:
        print("No citations")
    print("Evidence check:", answer["reason"])


if __name__ == "__main__":
    main()
