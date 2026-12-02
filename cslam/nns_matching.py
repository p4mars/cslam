#!/usr/bin/env python
import numpy as np


class NearestNeighborsMatching(object):
    """Nearest Neighbor matching of description vectors
    """

    def __init__(self, dim=None):
        """Initialization

        Args:
            dim (int, optional): Global descriptor size. Defaults to None.
        """
        self.n = 0
        self.dim = dim
        self.items = dict()
        self.data = []
        self.norms = np.zeros(0)
        if dim is not None:
            self.data = np.zeros((1000, dim), dtype=np.float64)
            self.norms = np.zeros(1000)

    def add_item(self, vector, item):
        """Add item to the matching list

        Args:
            vector (np.array): descriptor
            item: identification info (e.g., int)
        """
        assert vector.ndim == 1
        if self.n >= len(self.data):
            if self.dim is None:
                self.dim = len(vector)
                self.data = np.zeros((1000, self.dim), dtype=np.float64)
                self.norms = np.zeros(1000)
            else:
                self.data.resize((2 * len(self.data), self.dim),
                                 refcheck=False)
                self.norms.resize(2 * len(self.norms), refcheck=False)
        self.items[self.n] = item
        self.data[self.n] = vector
        self.norms[self.n] = np.linalg.norm(self.data[self.n])
        self.n += 1

    def search(self, query, k):  # searching from 100000 items consume 30ms
        """Search for nearest neighbors

        Args:
            query (np.array): descriptor to match
            k (int): number of best matches to return

        Returns:
            list(int, np.array): best matches
        """
        if len(self.data) == 0:
            return [], []

        # Cosine similarity to all stored descriptors at once. Same values as
        # 1 - scipy.spatial.distance.cosine per row (float64), but one matrix-vector
        # product instead of a Python loop: the loop took ~20 us per item and made the
        # loop closure detection node fall behind as the descriptor database grew.
        # Stored as float64 with cached norms, so a query copies nothing.
        query = np.asarray(query, dtype=np.float64).ravel()
        with np.errstate(divide='ignore', invalid='ignore'):
            similarities = (self.data[:self.n] @ query) / (
                self.norms[:self.n] * np.linalg.norm(query))

        ns = np.argsort(similarities)[::-1][:k]
        return [self.items[n] for n in ns], similarities[ns]

    def search_best(self, query):
        """Search for the nearest neighbor

        Args:
            query (np.array): descriptor to match

        Returns:
            int, np.array: best match
        """
        if len(self.data) == 0:
            return None, None

        items, similarities = self.search(query, 1)
        return items[0], similarities[0]