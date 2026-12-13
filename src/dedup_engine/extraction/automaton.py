"""Overlapping title pattern search."""
from collections import deque


class AhoCorasick:
    """Find all overlapping patterns with half-open character offsets."""
    def __init__(self, patterns):
        self.next = [{}]
        self.fail = [0]
        self.out = [[]]
        for pattern in sorted(patterns):
            if not pattern:
                continue
            node = 0
            for ch in pattern:
                if ch not in self.next[node]:
                    self.next[node][ch] = len(self.next)
                    self.next.append({})
                    self.fail.append(0)
                    self.out.append([])
                node = self.next[node][ch]
            self.out[node].append(pattern)
        queue = deque(self.next[0].values())
        while queue:
            node = queue.popleft()
            for ch, child in self.next[node].items():
                queue.append(child)
                f = self.fail[node]
                while f and ch not in self.next[f]:
                    f = self.fail[f]
                self.fail[child] = self.next[f].get(ch, 0)
                self.out[child].extend(self.out[self.fail[child]])
    def search(self, text):
        node = 0
        for i, ch in enumerate(text):
            while node and ch not in self.next[node]:
                node = self.fail[node]
            node = self.next[node].get(ch, 0)
            for pattern in self.out[node]:
                yield i + 1 - len(pattern), i + 1, pattern


