
import numpy as np


class RandomHyperplaneLSH:

    def __init__(
        self,
        n_tables=16,
        n_bits=8,
        random_state=42
    ):
        self.n_tables = n_tables
        self.n_bits = n_bits

        self.rng = np.random.default_rng(random_state)

        self.hyperplanes = None
        self.hash_tables = []

    def _hash(self, embeddings, table_index):

        projections = (
            embeddings @ self.hyperplanes[table_index].T
        )

        bits = projections >= 0

        powers = 1 << np.arange(self.n_bits)

        hashes = bits.astype(np.int64) @ powers

        return hashes

    def fit(self, candidate_embeddings):

        dimension = candidate_embeddings.shape[1]

        self.hyperplanes = self.rng.normal(
            size=(self.n_tables, self.n_bits, dimension)
        )

        self.hash_tables = []

        for table_index in range(self.n_tables):

            hashes = self._hash(
                candidate_embeddings,
                table_index
            )

            buckets = {}

            for candidate_index, hash_value in enumerate(hashes):

                key = int(hash_value)

                if key not in buckets:
                    buckets[key] = []

                buckets[key].append(candidate_index)

            self.hash_tables.append(buckets)

        return self

    def query(self, query_embedding):

        query_embedding = np.asarray(
            query_embedding
        ).reshape(1, -1)

        candidates = set()

        for table_index in range(self.n_tables):

            hash_value = self._hash(
                query_embedding,
                table_index
            )[0]

            key = int(hash_value)

            matching_bucket = self.hash_tables[
                table_index
            ].get(key, [])

            candidates.update(matching_bucket)

        return sorted(candidates)
