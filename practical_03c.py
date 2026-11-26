import nltk
from nltk.corpus import wordnet

nltk.download('wordnet')

print(wordnet.synsets("active"))
print(wordnet.lemma('active.a.01.active').antonyms())
