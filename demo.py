"""Collisions, memory and accuracy: hashed features against a real vocabulary."""
import time

import numpy as np

from fhash import collisions, features_of, vectorize

rng = np.random.default_rng(0)
TOPIC_WORDS = {
    0: "gradient loss batch optimizer epoch tensor matrix vector layer weight".split(),
    1: "query index vector search retrieval embedding chunk document rank score".split(),
}
COMMON = "the a of and to in for with on data model system run test".split()


def make_doc(label):
    """Mostly one topic, but with a healthy dose of the other: the classes overlap on purpose."""
    other = 1 - label
    words = list(rng.choice(COMMON, size=rng.integers(6, 14)))
    words += list(rng.choice(TOPIC_WORDS[label], size=rng.integers(3, 7)))
    words += list(rng.choice(TOPIC_WORDS[other], size=rng.integers(2, 6)))
    rng.shuffle(words)
    return " ".join(words)


docs = [(make_doc(i % 2), i % 2) for i in range(400)]
texts = [d for d, _ in docs]
labels = np.array([y for _, y in docs])

features = []
for text in texts:
    features.extend(features_of(text, (1, 2)))
distinct = set(features)
print(f"{len(texts)} documents, {len(features)} feature tokens, {len(distinct)} distinct features")
print()
print(f"{'dim':>7}{'buckets used':>14}{'collided features':>19}{'collision rate':>16}")
for dim in (256, 1024, 4096, 16384):
    out = collisions(features, dim)
    print(f"{dim:>7}{out['buckets_used']:>14}{out['collided_features']:>19}{out['collision_rate']:>16.4f}")


def train_logreg(X, y, epochs=1500, lr=1.0, l2=1e-4):
    X = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(X.shape[1])
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        w -= lr * (X.T @ (p - y) / len(y) + l2 * w)
    return w


def accuracy(w, X, y):
    X = np.hstack([X, np.ones((len(X), 1))])
    pred = ((1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))) > 0.5).astype(int)
    return float((pred == y).mean())


split = 320
print()
print("logistic regression on the same 400 documents (320 train, 80 test)")
print(f"{'features':<28}{'dim':>8}{'test acc':>10}{'vectorise ms':>14}")
vocab = {f: i for i, f in enumerate(sorted(distinct))}
t0 = time.perf_counter()
X_dict = np.zeros((len(texts), len(vocab)))
for row, text in enumerate(texts):
    for feature in features_of(text, (1, 2)):
        X_dict[row, vocab[feature]] += 1.0
dict_ms = (time.perf_counter() - t0) * 1000
w = train_logreg(X_dict[:split], labels[:split])
print(f"{'vocabulary (no collisions)':<28}{len(vocab):>8}"
      f"{accuracy(w, X_dict[split:], labels[split:]):>10.3f}{dict_ms:>14.1f}")

for label, dim, signed, norm in (("hashed, signed, L2", 4096, True, True),
                                 ("hashed, signed, raw counts", 4096, True, False),
                                 ("hashed, unsigned, raw counts", 4096, False, False),
                                 ("hashed, signed, raw counts", 256, True, False)):
    t0 = time.perf_counter()
    X_hash = np.vstack([vectorize(t, dim=dim, ngram_range=(1, 2), signed=signed,
                                  normalize_l2=norm) for t in texts])
    hash_ms = (time.perf_counter() - t0) * 1000
    w = train_logreg(X_hash[:split], labels[:split])
    print(f"{label:<28}{dim:>8}"
          f"{accuracy(w, X_hash[split:], labels[split:]):>10.3f}{hash_ms:>14.1f}")

print()
print(f"vocabulary matrix: {X_dict.nbytes / 1024:.0f} KiB for {len(vocab)} columns; "
      f"a hashed matrix at 4096 is fixed at {400 * 4096 * 8 / 1024:.0f} KiB whatever the corpus")
