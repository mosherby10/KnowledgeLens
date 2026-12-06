import re
from pathlib import Path

import numpy as np

from embedding import TfidfEmbedder
from vector_search import HNSWIndex, exact_search


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "does",
    "during", "for", "from", "how", "in", "into", "is", "it", "its", "of",
    "on", "or", "that", "the", "their", "this", "to", "use", "used", "using",
    "what", "when", "where", "which", "who", "why", "with", "would", "should",
    "could", "do", "did", "does", "explain", "describe", "show", "tell", "please",
    "lab", "course", "guide", "according", "section", "implemented", "implementation",
    "does", "doesn", "into", "after", "before", "also", "then", "than", "there",
    "their", "these", "those", "how", "many", "much", "about", "from", "each",
    "page", "pages", "index", "indexes", "database", "data", "guide", "lab",
    "course", "method", "methods", "query", "queries", "search", "searches",
    "result", "results", "system", "systems", "used", "use", "using", "implement",
    "implementation", "file", "files", "student", "students", "task", "practice",
    "program", "python", "code", "run", "running", "example", "examples", "compared",
    "comparison", "shown", "called", "based", "following", "following"
}


def load_documents(docs_dir):
    root = Path(docs_dir)
    documents = []

    for path in sorted(root.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        if text.strip():
            documents.append({
                "source_path": path.relative_to(root).as_posix(),
                "text": text
            })

    return documents


def split_sections(text):
    sections = []
    heading_stack = []
    current_lines = []
    current_heading = ""

    for line in text.splitlines():
        stripped = line.strip()

        if stripped.startswith("#"):
            if current_lines:
                sections.append((current_heading, "\n".join(current_lines)))
                current_lines = []

            level = len(stripped) - len(stripped.lstrip("#"))
            heading = stripped[level:].strip()
            heading_stack = heading_stack[:level - 1]
            heading_stack.append(heading)
            current_heading = " > ".join(heading_stack)
        elif stripped:
            current_lines.append(stripped)

    if current_lines:
        sections.append((current_heading, "\n".join(current_lines)))

    if not sections and text.strip():
        sections.append(("", text.strip()))

    return sections


def chunk_documents(documents, chunk_size=100, overlap=20):
    chunk_size = int(chunk_size)
    overlap = int(overlap)

    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    chunk_number = 1
    step = chunk_size - overlap

    for document in documents:
        sections = split_sections(document["text"])

        for heading, body in sections:
            section_text = body
            words = section_text.split()
            start = 0

            while start < len(words):
                selected_words = words[start:start + chunk_size]
                chunk_text = " ".join(selected_words).strip()

                if chunk_text:
                    chunks.append({
                        "chunk_id": f"chunk_{chunk_number:04d}",
                        "source_path": document["source_path"],
                        "heading": heading,
                        "text": chunk_text
                    })
                    chunk_number += 1

                if start + chunk_size >= len(words):
                    break

                start += step

    return chunks


def build_prompt(question, retrieved):
    context_parts = []

    for number, item in enumerate(retrieved, start=1):
        context_parts.append(
            f"[{number}] {item['chunk_id']} | {item['source_path']} | {item['heading']}\n{item['text']}"
        )

    context = "\n\n".join(context_parts)
    return (
        "Answer the question using only the evidence below. "
        "If the evidence does not support an answer, say that there is insufficient evidence. "
        "Cite every factual statement with the supplied chunk identifier.\n\n"
        f"Question: {question}\n\nEvidence:\n{context}\n\nAnswer:"
    )


def meaningful_terms(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    result = set()

    for word in words:
        if word in STOP_WORDS or len(word) <= 2 or word.isdigit():
            continue
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("ing") and len(word) > 5:
            word = word[:-3]
        elif word.endswith("ed") and len(word) > 4:
            word = word[:-2]
        elif word.endswith("s") and not word.endswith("ss") and len(word) > 4:
            word = word[:-1]
        result.add(word)

    return result


def answer_question(question, retrieved, min_similarity=0.03, min_coverage=0.60):
    if not retrieved:
        return {
            "answer": "Insufficient evidence to answer the question.",
            "citations": [],
            "supported": False,
            "reason": "No usable query vector or no retrieved passages.",
            "coverage": 0.0
        }

    if retrieved[0]["score"] < min_similarity:
        return {
            "answer": "Insufficient evidence to answer the question.",
            "citations": [],
            "supported": False,
            "reason": "The best retrieved passage is below the minimum similarity score.",
            "coverage": 0.0
        }

    question_terms = meaningful_terms(question)
    context_terms = set()

    for item in retrieved:
        context_terms.update(meaningful_terms(item["text"]))

    if not question_terms:
        return {
            "answer": "Insufficient evidence to answer the question.",
            "citations": [],
            "supported": False,
            "reason": "The question does not contain searchable terms.",
            "coverage": 0.0
        }

    matched_terms = question_terms.intersection(context_terms)
    coverage = len(matched_terms) / len(question_terms)

    if coverage < min_coverage:
        return {
            "answer": "Insufficient evidence to answer the question.",
            "citations": [],
            "supported": False,
            "reason": "The retrieved passages do not cover enough of the question terms.",
            "coverage": coverage
        }

    sentence_results = []

    for item in retrieved:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", item["text"])

        for sentence in sentences:
            sentence = sentence.strip(" |\t-#")
            sentence_terms = meaningful_terms(sentence)
            overlap_count = len(question_terms.intersection(sentence_terms))

            minimum_overlap = 1 if len(question_terms) == 1 else 2
            if overlap_count >= minimum_overlap and len(sentence) > 15:
                sentence_results.append({
                    "sentence": sentence,
                    "chunk_id": item["chunk_id"],
                    "source_path": item["source_path"],
                    "score": item["score"],
                    "overlap": overlap_count
                })

    sentence_results.sort(
        key=lambda item: (item["overlap"], item["score"]),
        reverse=True
    )

    selected = []
    question_parts = re.split(r"\band\s+how\b", question, flags=re.IGNORECASE)

    if len(question_parts) > 1:
        for part in question_parts:
            part_terms = meaningful_terms(part)
            best_item = None
            best_key = (0, 0.0, 0)

            for item in sentence_results:
                sentence_terms = meaningful_terms(item["sentence"])
                overlap_count = len(part_terms.intersection(sentence_terms))

                candidate_key = (
                    overlap_count,
                    item["score"],
                    -len(item["sentence"])
                )

                if candidate_key > best_key:
                    best_key = candidate_key
                    best_item = item

            if best_item is not None and best_key[0] >= 2:
                if best_item["sentence"] not in [x["sentence"] for x in selected]:
                    selected.append(best_item)

    if not selected:
        used_sources = set()

        for item in sentence_results:
            if item["source_path"] not in used_sources:
                selected.append(item)
                used_sources.add(item["source_path"])

            if len(selected) == 2:
                break

    if len(selected) < 2:
        for item in sentence_results:
            if item not in selected and item["chunk_id"] not in [x["chunk_id"] for x in selected]:
                selected.append(item)

            if len(selected) == 2:
                break

    expanded_selected = []

    for item in selected:
        source_item = next(
            (chunk for chunk in retrieved if chunk["chunk_id"] == item["chunk_id"]),
            None
        )

        if source_item is not None:
            sentences = [
                part.strip(" |\t-#")
                for part in re.split(r"(?<=[.!?])\s+|\n+", source_item["text"])
            ]

            try:
                position = sentences.index(item["sentence"])
            except ValueError:
                position = -1

            dependent_starters = (
                "Otherwise", "They", "It", "This", "These", "Those", "Such"
            )

            if position > 0 and item["sentence"].startswith(dependent_starters):
                previous = sentences[position - 1]

                if previous and previous not in [x["sentence"] for x in expanded_selected]:
                    expanded_selected.append({
                        **item,
                        "sentence": previous
                    })

        if item["sentence"] not in [x["sentence"] for x in expanded_selected]:
            expanded_selected.append(item)

    selected = expanded_selected

    if not selected:
        return {
            "answer": "Insufficient evidence to answer the question.",
            "citations": [],
            "supported": False,
            "reason": "No answer sentence could be extracted from the evidence.",
            "coverage": coverage
        }

    citations = list(dict.fromkeys(item["chunk_id"] for item in selected))
    answer_parts = [f"{item['sentence']} [{item['chunk_id']}]" for item in selected]

    return {
        "answer": " ".join(answer_parts),
        "citations": citations,
        "supported": True,
        "reason": "The answer was extracted from retrieved passages and passed the evidence checks.",
        "coverage": coverage
    }


class RAGEngine:
    def __init__(self, docs_dir, chunk_size=100, overlap=20, method="exact", M=8, ef=50,
                 min_similarity=0.03, min_coverage=0.60):
        self.documents = load_documents(docs_dir)
        if not self.documents:
            raise ValueError("No Markdown documents were found. Run prepare_docs.py first.")

        self.chunks = chunk_documents(self.documents, chunk_size, overlap)
        if not self.chunks:
            raise ValueError("No non-empty chunks were created")

        self.embedder = TfidfEmbedder().fit([item["text"] for item in self.chunks])
        self.vectors = self.embedder.transform([item["text"] for item in self.chunks])
        self.method = method
        self.ef = ef
        self.min_similarity = min_similarity
        self.min_coverage = min_coverage
        self.index = HNSWIndex(self.vectors, M=M) if method == "hnsw" else None

    def retrieve(self, question, k=5, method=None, ef=None, return_trace=False):
        query_vector = self.embedder.transform_one(question)
        if np.linalg.norm(query_vector) == 0:
            if return_trace:
                return [], None
            return []

        selected_method = method or self.method
        selected_ef = ef if ef is not None else self.ef

        if selected_method == "exact":
            results = exact_search(query_vector, self.vectors, k)
            trace = None
        elif selected_method == "hnsw":
            index = self.index if self.index is not None else HNSWIndex(self.vectors)
            if return_trace:
                results, trace = index.search(query_vector, k, selected_ef, True)
            else:
                results = index.search(query_vector, k, selected_ef)
                trace = None
        else:
            raise ValueError("Search method must be exact or hnsw")

        retrieved = []
        for index, score in results:
            item = dict(self.chunks[index])
            item["score"] = score
            retrieved.append(item)

        if return_trace:
            return retrieved, trace
        return retrieved

    def answer(self, question, retrieved):
        return answer_question(
            question,
            retrieved,
            min_similarity=self.min_similarity,
            min_coverage=self.min_coverage
        )
