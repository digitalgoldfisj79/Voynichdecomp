# same integers as distance.levenshtein, faster (rapidfuzz, C)
from rapidfuzz.distance import Levenshtein as _L
def levenshtein(a, b, *k, **q): return _L.distance(a, b)
