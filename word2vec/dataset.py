import numpy as np
from collections import Counter
import random


class Word2VecDataset:
    def __init__(self, text, window_size=2, min_count=5, subsample_t=1e-5):
        self.window_size = window_size
        self.subsample_t = subsample_t

        tokens = text.lower().split()
        counts = Counter(tokens)

        # Remove rare words
        filtered_words = [
            word for word, c in counts.items()
            if c >= min_count
        ]

        self.vocab = {
            word: i
            for i, word in enumerate(filtered_words)
        }

        self.index2word = {i: w for w, i in self.vocab.items()}
        self.word_counts = np.array([
            counts[w] for w in filtered_words
        ], dtype=np.float64)

        self.total_count = np.sum(self.word_counts)

        self.word_freq = self.word_counts / self.total_count

        # Subsampling probability
        self.discard_prob = 1 - np.sqrt(
            self.subsample_t / self.word_freq
        )

        # Negative sampling distribution
        self.neg_distribution = self.word_freq ** 0.75
        self.neg_distribution /= np.sum(self.neg_distribution)

        self.tokens = [
            self.vocab[w]
            for w in tokens
            if w in self.vocab
            and random.random() > self.discard_prob[self.vocab[w]]
        ]

    def generate_pairs(self):
        for i, center in enumerate(self.tokens):
            window = random.randint(1, self.window_size)
            for j in range(
                max(0, i - window),
                min(len(self.tokens), i + window + 1)
            ):
                if i != j:
                    yield center, self.tokens[j]

    def sample_negatives(self, k):
        return np.random.choice(
            len(self.vocab),
            size=k,
            p=self.neg_distribution
        )