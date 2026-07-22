import timeit

setup = """
from collections import Counter
import numpy as np

# A typical protein sequence length ~400
sequence = "MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAMRRYQGIQTCKIPGKVLSDLDAKIKAYNLTVEGVEGFVRYSRVKEAKQAKDKQ" * 10
groups = [
  'C',
  'STPAG',
  'NDEQ',
  'HRK',
  'MILV',
  'FYW'
]

def method_count():
  vector = []
  length = len(sequence)
  for group in groups:
    count = sum(sequence.count(aa) for aa in group)
    vector.append(count / length)
  return np.array(vector)

def method_counter():
  counts = Counter(sequence)
  vector = []
  length = len(sequence)
  for group in groups:
    count = sum(counts[aa] for aa in group)
    vector.append(count / length)
  return np.array(vector)

def method_dict():
  counts = {}
  for aa in sequence:
    counts[aa] = counts.get(aa, 0) + 1
  vector = []
  length = len(sequence)
  for group in groups:
    count = sum(counts.get(aa, 0) for aa in group)
    vector.append(count / length)
  return np.array(vector)
"""

print("str.count():", timeit.timeit("method_count()", setup=setup, number=10000))
print("Counter():  ", timeit.timeit("method_counter()", setup=setup, number=10000))
print("dict loop:  ", timeit.timeit("method_dict()", setup=setup, number=10000))
