import json
import re
from pathlib import Path

from rag import RAGEngine


ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "docs"
QUESTIONS_FILE = ROOT / "rag_questions.json"
RESULTS_FILE = ROOT / "rag_evaluation_results.json"


def check_answer(answer, retrieved, expected_sources):
    if not expected_sources:
        return False

    if not answer["supported"]:
        return False

    retrieved_by_id = {item["chunk_id"]: item for item in retrieved}
    cited_sources = set()
    all_sentences_match = True

    for sentence, chunk_id in re.findall(r"([^\[]+?) \[(chunk_\d+)\]", answer["answer"]):
        item = retrieved_by_id.get(chunk_id)
        if item is None or sentence.strip() not in item["text"]:
            all_sentences_match = False
        else:
            cited_sources.add(item["source_path"])

    return set(expected_sources).issubset(cited_sources) and all_sentences_match


def run_case(engine, question, k):
    retrieved = engine.retrieve(question, k=k)
    answer = engine.answer(question, retrieved)
    return retrieved, answer


def result_record(question_data, retrieved, answer, supported):
    return {
        "id": question_data["id"],
        "type": question_data["type"],
        "question": question_data["question"],
        "expected_sources": question_data["expected_sources"],
        "retrieved": [
            {
                "chunk_id": item["chunk_id"],
                "source_path": item["source_path"],
                "score": round(item["score"], 6),
                "text": item["text"]
            }
            for item in retrieved
        ],
        "answer": answer["answer"],
        "citations": answer["citations"],
        "coverage": round(answer["coverage"], 4),
        "reason": answer["reason"],
        "supported_by_source_text": supported,
        "abstention_correct": not answer["supported"] if question_data["unsupported"] else False
    }


def main():
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    engine = RAGEngine(
        DOCS_DIR,
        chunk_size=100,
        overlap=20,
        method="exact",
        min_similarity=0.03,
        min_coverage=0.60
    )

    records = []
    for question_data in questions:
        retrieved, answer = run_case(engine, question_data["question"], 5)
        supported = check_answer(answer, retrieved, question_data["expected_sources"])
        records.append(result_record(question_data, retrieved, answer, supported))

    direct_question = questions[0]
    k_comparison = {}
    for k in [2, 5]:
        retrieved, answer = run_case(engine, direct_question["question"], k)
        k_comparison[str(k)] = {
            "retrieved_sources": [item["source_path"] for item in retrieved],
            "scores": [round(item["score"], 6) for item in retrieved],
            "answer": answer["answer"],
            "citations": answer["citations"],
            "supported_by_source_text": check_answer(answer, retrieved, direct_question["expected_sources"])
        }

    chunk_comparison = {}
    for chunk_size, overlap in [(100, 20), (200, 40)]:
        comparison_engine = RAGEngine(
            DOCS_DIR,
            chunk_size=chunk_size,
            overlap=overlap,
            method="exact",
            min_similarity=0.03,
            min_coverage=0.60
        )
        retrieved, answer = run_case(comparison_engine, direct_question["question"], 5)
        chunk_comparison[f"{chunk_size}/{overlap}"] = {
            "chunk_count": len(comparison_engine.chunks),
            "retrieved_sources": [item["source_path"] for item in retrieved],
            "scores": [round(item["score"], 6) for item in retrieved],
            "answer": answer["answer"],
            "citations": answer["citations"],
            "supported_by_source_text": check_answer(answer, retrieved, direct_question["expected_sources"])
        }

    output = {
        "settings": {
            "embedding": "scikit-learn TF-IDF",
            "search_method": "exact",
            "chunk_size": 100,
            "overlap": 20,
            "k": 5,
            "minimum_similarity": 0.03,
            "minimum_question_term_coverage": 0.60
        },
        "cases": records,
        "k_comparison_for_Q1": k_comparison,
        "chunking_comparison_for_Q1": chunk_comparison
    }

    RESULTS_FILE.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("RAG evaluation")
    print(f"{'ID':<6}{'Type':<34}{'Retrieved sources':<36}{'Source check':<14}")
    for record in records:
        sources = ", ".join(dict.fromkeys(x["source_path"] for x in record["retrieved"]))
        print(f"{record['id']:<6}{record['type']:<34}{sources[:34]:<36}{str(record['supported_by_source_text']):<14}")

    print("\nk = 2 and k = 5 comparison for Q1")
    for k, item in k_comparison.items():
        print("k =", k, "sources =", item["retrieved_sources"], "scores =", item["scores"])

    print("\nChunking comparison for Q1")
    for config, item in chunk_comparison.items():
        print(config, "chunks =", item["chunk_count"], "sources =", item["retrieved_sources"], "scores =", item["scores"])

    print("\nSaved:", RESULTS_FILE.name)


if __name__ == "__main__":
    main()
