"""Original deterministic UnionFind implementation."""

class UnionFind:

    def __init__(self, keys):
        self.parent = {key: key for key in keys}

    def find(self, key):

        while self.parent[key] != key:

            self.parent[key] = self.parent[
                self.parent[key]
            ]

            key = self.parent[key]

        return key

    def union(self, a, b):

        a = self.find(a)
        b = self.find(b)

        if a == b:
            return False

        first, second = sorted((a, b))

        self.parent[second] = first

        return True

