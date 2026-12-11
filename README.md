# feature-hashing

The hashing trick with no vocabulary: text features are hashed straight into a fixed-width vector,
with an optional sign bit, so memory is set by the width and unseen words cost nothing. The demo
measures what collisions cost in accuracy against a real vocabulary.

## Layout

```
fhash/hashing.py      tokens, ngrams, features_of, feature_index, vectorize, collisions
tests/test_hashing.py 11 tests: stability, sign bits, normalisation, collision counting
demo.py               the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
400 documents, 13530 feature tokens, 1104 distinct features

    dim  buckets used  collided features  collision rate
    256           252                852          0.7717
   1024           664                440          0.3986
   4096           977                127          0.1150
  16384          1071                 33          0.0299

logistic regression on the same 400 documents (320 train, 80 test)
features                         dim  test acc  vectorise ms
vocabulary (no collisions)      1104     0.675           4.7
hashed, signed, L2              4096     0.613          17.5
hashed, signed, raw counts      4096     0.700          16.8
hashed, unsigned, raw counts    4096     0.625          14.6
hashed, signed, raw counts       256     0.575          13.6

vocabulary matrix: 3450 KiB for 1104 columns; a hashed matrix at 4096 is fixed at 12800 KiB whatever the corpus
```

`python -m pytest -q`:

```
11 passed in 0.04s
```

## What the numbers say

- Collisions follow the birthday-problem curve: at 1104 distinct features the rate is 0.77 at 256
  buckets, 0.40 at 1024, 0.115 at 4096 and 0.030 at 16384.
- Accuracy does not simply track collision rate. On 400 overlapping two-topic documents, the
  vocabulary model reaches 0.675 on the test split, hashed signed counts at 4096 reach 0.700, the
  same features L2-normalised reach 0.613, unsigned hashing 0.625, and dropping to 256 buckets
  costs the most at 0.575. Normalising the counts, not the collisions, is what hurt here.
- Hashing is slower to vectorise per document (13 to 19 ms for 400 documents against 4.7 ms for the
  vocabulary build, which reuses a precomputed feature list) and larger as a dense matrix: 12800 KiB
  at 4096 columns against 3450 KiB for 1104 vocabulary columns. The gain is that the hashed width
  never grows, so it wins once the vocabulary is bigger than the width.

## Limits

- Unigrams and bigrams only, counts only. No TF-IDF, no sublinear scaling, no feature selection.
- The demo trains a plain logistic regression with fixed settings; the accuracy gaps are within a
  few points of seed noise at 80 test documents, so treat the ordering as a hint.
- Dense numpy vectors throughout, which defeats the memory argument for small corpora. Sparse
  output or an on-the-fly matrix would be the honest next step.
- blake2b per feature is stable but slow compared with a compiled hasher; the demo's timing includes
  that cost.
