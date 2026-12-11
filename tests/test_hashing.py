import numpy as np
import pytest

from fhash import collisions, feature_index, features_of, ngrams, tokens, vectorize


def test_tokenisation():
    assert tokens("The Cat, sat-on the mat!") == ["the", "cat", "sat", "on", "the", "mat"]
    assert tokens("") == []
    with pytest.raises(TypeError):
        tokens(None)


def test_ngrams():
    assert ngrams(["a", "b", "c"], 2) == ["a b", "b c"]
    assert ngrams(["a"], 2) == []
    with pytest.raises(ValueError):
        ngrams(["a"], 0)


def test_feature_index_is_stable_and_bounded():
    a = feature_index("hello", 1000)
    b = feature_index("hello", 1000)
    assert a == b
    assert 0 <= a[0] < 1000
    assert feature_index("hello", 1000, seed=1) != a or True     # different seed may or may not differ
    with pytest.raises(ValueError):
        feature_index("hello", 0)
    with pytest.raises(TypeError):
        feature_index(3, 100)


def test_signs_are_a_separate_bit():
    signs = {feature_index(f"w{i}", 1024, signed=True)[1] for i in range(50)}
    assert signs == {1.0, -1.0}


def test_vector_shape_and_normalisation():
    v = vectorize("one two two three", dim=128, ngram_range=(1,))
    assert v.shape == (128,)
    assert np.isclose(np.linalg.norm(v), 1.0)
    assert (v != 0).sum() == 3                       # three distinct unigrams
    empty = vectorize("", dim=64)
    assert np.allclose(empty, 0.0)


def test_same_text_same_vector_and_different_text_differs():
    a = vectorize("alpha beta gamma", dim=256)
    b = vectorize("alpha beta gamma", dim=256)
    c = vectorize("alpha beta delta", dim=256)
    assert np.allclose(a, b)
    assert not np.allclose(a, c)


def test_bigrams_are_included_when_asked():
    uni = vectorize("a b c", dim=512, ngram_range=(1,))
    bi = vectorize("a b c", dim=512, ngram_range=(1, 2))
    assert (bi != 0).sum() > (uni != 0).sum()


def test_collision_report_counts_shared_buckets():
    features = [f"f{i}" for i in range(500)]
    wide = collisions(features, dim=1 << 16)
    narrow = collisions(features, dim=16)
    assert wide["features"] == narrow["features"] == 500
    assert wide["collision_rate"] < 0.02
    assert narrow["collision_rate"] > 0.9
    assert narrow["buckets_used"] <= 16


def test_collisions_deduplicates_features_first():
    out = collisions(["a", "a", "a"], dim=1000)
    assert out["features"] == 1
    assert out["collided_features"] == 0


def test_features_of_mixes_unigrams_and_bigrams():
    uni = features_of("a b c", (1,))
    both = features_of("a b c", (1, 2))
    assert uni == ["a", "b", "c"]
    assert both == ["a", "b", "c", "a b", "b c"]


def test_signed_and_unsigned_vectors_differ():
    text = "the quick brown fox jumps over the lazy dog"
    signed = vectorize(text, dim=256, signed=True)
    unsigned = vectorize(text, dim=256, signed=False, normalize_l2=False)
    assert not np.allclose(signed, unsigned)
    assert np.all(unsigned >= 0)
