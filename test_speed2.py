import timeit

setup = """
import numpy as np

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

def method_numpy():
  arr = np.frombuffer(sequence.encode('ascii'), dtype=np.uint8)
  counts = np.bincount(arr, minlength=256)
  vector = []
  length = len(sequence)
  for group in groups:
    count = sum(counts[ord(aa)] for aa in group)
    vector.append(count / length)
  return np.array(vector)

"""

print("str.count():", timeit.timeit("method_count()", setup=setup, number=10000))
print("np.bincount():  ", timeit.timeit("method_numpy()", setup=setup, number=10000))
