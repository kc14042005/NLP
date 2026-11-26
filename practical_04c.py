import nltk
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('punkt_tab')

str = "I love to study Natural Language Processing in Python"
print(word_tokenize(str))
