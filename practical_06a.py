import nltk
from nltk import tokenize
from nltk import tag
from nltk import chunk

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('maxent_ne_chunker')
nltk.download('maxent_ne_chunker_tab')
nltk.download('words')

para = "Hello! My name is mcc. Today you'll be learning NLTK."
sents = tokenize.sent_tokenize(para)
print("\nsentence tokenization\n===================\n", sents)

print("\nword tokenization\n===================\n")
words = []
for index in range(len(sents)):
    words.append(tokenize.word_tokenize(sents[index]))
    print(words[index])

tagged_words = []
for index in range(len(sents)):
    tagged_words.append(tag.pos_tag(words[index]))
print("\nPOS Tagging\n===========\n", tagged_words)

tree = []
for index in range(len(sents)):
    tree.append(chunk.ne_chunk(tagged_words[index]))
print("\nchunking\n========\n")
print(tree)
