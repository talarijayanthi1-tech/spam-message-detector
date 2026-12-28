"""Spam classifier: TF-IDF + Naive Bayes written in plain Python."""
import math
import os
import random
import re
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
FULL = os.path.join(BASE, "data", "SMSSpamCollection")  # full dataset (optional)
SAMPLE = os.path.join(BASE, "data", "sample.tsv")       # small demo data


def load_data():
    """Return a list of (label, message) pairs and the file used."""
    path = FULL if os.path.exists(FULL) else SAMPLE
    with open(path, encoding="utf-8") as f:
        rows = [line.rstrip("\n").split("\t", 1) for line in f if "\t" in line]
    return rows, path


def tokens(text):
    return re.findall(r"\b\w\w+\b", text.lower())


class Probs(list):
    def argmax(self):
        return self.index(max(self))


class SpamModel:
    def __init__(self, rows, alpha=0.1):
        docs = [(label, Counter(tokens(text))) for label, text in rows]

        # IDF: words found in fewer messages get more weight
        seen_in = Counter(word for _, counts in docs for word in counts)
        self.idf = {w: math.log((1 + len(docs)) / (1 + n)) + 1
                    for w, n in seen_in.items()}

        # Add up TF-IDF weights of every word for each class
        self.classes_ = sorted({label for label, _ in docs})
        totals = {c: defaultdict(float) for c in self.classes_}
        for label, counts in docs:
            for word, value in self.tfidf(counts).items():
                totals[label][word] += value

        # Naive Bayes: probability of each class and of each word in it
        sizes = Counter(label for label, _ in docs)
        self.prior = {c: math.log(sizes[c] / len(docs)) for c in self.classes_}
        self.word_prob = {}
        for c in self.classes_:
            total = sum(totals[c].values()) + alpha * len(self.idf)
            self.word_prob[c] = {w: math.log((totals[c].get(w, 0) + alpha) / total)
                                 for w in self.idf}

    def tfidf(self, counts):
        values = {w: n * self.idf[w] for w, n in counts.items() if w in self.idf}
        length = math.sqrt(sum(v * v for v in values.values())) or 1
        return {w: v / length for w, v in values.items()}

    def predict_proba(self, messages):
        results = []
        for text in messages:
            values = self.tfidf(Counter(tokens(text)))
            scores = [self.prior[c] + sum(v * self.word_prob[c][w]
                                          for w, v in values.items())
                      for c in self.classes_]
            top = max(scores)
            exp = [math.exp(s - top) for s in scores]
            results.append(Probs(e / sum(exp) for e in exp))
        return results

    def predict(self, message):
        probs = self.predict_proba([message])[0]
        return self.classes_[probs.argmax()]


def train():
    rows, _ = load_data()
    return SpamModel(rows)


if __name__ == "__main__":
    rows, path = load_data()
    train_rows, test_rows = [], []
    random.seed(42)
    for c in ("ham", "spam"):            # keep the same class mix in both parts
        group = [r for r in rows if r[0] == c]
        random.shuffle(group)
        cut = len(group) // 5
        test_rows += group[:cut]
        train_rows += group[cut:]
    model = SpamModel(train_rows)
    pairs = [(label, model.predict(text)) for label, text in test_rows]
    tp = sum(a == "spam" and p == "spam" for a, p in pairs)
    print("Data:", os.path.basename(path), "| messages:", len(rows))
    print("Accuracy :", round(sum(a == p for a, p in pairs) / len(pairs), 3))
    print("Precision:", round(tp / max(1, sum(p == "spam" for _, p in pairs)), 3))
    print("Recall   :", round(tp / max(1, sum(a == "spam" for a, _ in pairs)), 3))
