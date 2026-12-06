import heapq
import numpy as np


def cosine_scores(query_vector, vectors):
    query_vector = np.asarray(query_vector, dtype=float)
    vectors = np.asarray(vectors, dtype=float)

    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)

    if vectors.size == 0:
        return np.array([], dtype=float)

    if query_vector.ndim != 1 or vectors.shape[1] != len(query_vector):
        raise ValueError("Query and stored vectors must have the same dimensions")

    query_length = np.linalg.norm(query_vector)
    vector_lengths = np.linalg.norm(vectors, axis=1)

    if query_length == 0:
        return np.zeros(len(vectors), dtype=float)

    lengths = vector_lengths * query_length
    lengths[lengths == 0] = 1
    return np.dot(vectors, query_vector) / lengths


def exact_search(query_vector, vectors, k):
    if k < 1:
        raise ValueError("k must be at least 1")

    scores = cosine_scores(query_vector, vectors)
    if len(scores) == 0 or np.linalg.norm(query_vector) == 0:
        return []

    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(index), float(scores[index])) for index in order]


class HNSWIndex:
    def __init__(self, vectors, M=8, seed=42):
        self.vectors = np.asarray(vectors, dtype=float)
        if self.vectors.ndim != 2:
            raise ValueError("Vectors must be a two-dimensional array")
        if M < 2:
            raise ValueError("M must be at least 2")

        self.M = int(M)
        self.random = np.random.default_rng(seed)
        self.levels = []
        self.neighbors = []
        self.entry_point = None
        self.max_level = -1

        for index in range(len(self.vectors)):
            self.add(index)

    def random_level(self):
        level = 0
        while self.random.random() < 1.0 / self.M and level < 8:
            level += 1
        return level

    def add(self, index):
        level = self.random_level()
        self.levels.append(level)
        self.neighbors.append([[] for _ in range(level + 1)])

        if self.entry_point is None:
            self.entry_point = index
            self.max_level = level
            return

        highest_layer = min(level, self.max_level)

        for layer in range(highest_layer + 1):
            candidates = []

            for other in range(index):
                if self.levels[other] >= layer:
                    candidates.append(other)

            if not candidates:
                continue

            scores = cosine_scores(self.vectors[index], self.vectors[candidates])
            ranked = sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)

            for other, score in ranked[:self.M]:
                if other not in self.neighbors[index][layer]:
                    self.neighbors[index][layer].append(other)
                if index not in self.neighbors[other][layer]:
                    self.neighbors[other][layer].append(index)

        if level > self.max_level:
            self.entry_point = index
            self.max_level = level

    def search(self, query_vector, k=10, ef=50, return_trace=False):
        if k < 1:
            raise ValueError("k must be at least 1")

        if self.entry_point is None or np.linalg.norm(query_vector) == 0:
            if return_trace:
                return [], {"entry_point": None, "layer_transitions": [], "layer0_candidates": []}
            return []

        query_vector = np.asarray(query_vector, dtype=float)
        current = self.entry_point
        current_score = float(cosine_scores(query_vector, self.vectors[[current]])[0])

        trace = {
            "entry_point": int(current),
            "layer_transitions": [],
            "layer0_candidates": []
        }

        for layer in range(self.max_level, 0, -1):
            start_index = current
            moved = []

            while True:
                best_index = current
                best_score = current_score

                for neighbor in self.neighbors[current][layer]:
                    score = float(cosine_scores(query_vector, self.vectors[[neighbor]])[0])
                    if score > best_score:
                        best_index = neighbor
                        best_score = score

                if best_index == current:
                    break

                current = best_index
                current_score = best_score
                moved.append(int(current))

            trace["layer_transitions"].append({
                "layer": int(layer),
                "start": int(start_index),
                "end": int(current),
                "moves": moved
            })

        ef = max(int(ef), int(k), 1)
        visited = {current}
        candidates = [(-current_score, current)]
        expanded = 0

        while candidates and expanded < ef:
            negative_score, index = heapq.heappop(candidates)
            expanded += 1

            for neighbor in self.neighbors[index][0]:
                if neighbor in visited:
                    continue

                visited.add(neighbor)
                score = float(cosine_scores(query_vector, self.vectors[[neighbor]])[0])
                heapq.heappush(candidates, (-score, neighbor))

        final_scores = []
        for index in visited:
            score = float(cosine_scores(query_vector, self.vectors[[index]])[0])
            final_scores.append((index, score))

        final_scores.sort(key=lambda item: item[1], reverse=True)
        results = [(int(index), float(score)) for index, score in final_scores[:k]]
        trace["layer0_candidates"] = [int(index) for index, score in results]
        trace["visited_count"] = len(visited)

        if return_trace:
            return results, trace

        return results
