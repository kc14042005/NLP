import nltk
from nltk.tag import DefaultTagger
from nltk.corpus import treebank

nltk.download('treebank')

exptagger = DefaultTagger('NN')
testsentences = treebank.tagged_sents()[1000:]
print(exptagger.evaluate(testsentences))

exptagger = DefaultTagger('NN')
print(exptagger.tag_sents([['Hi', ','], ['How', 'are', 'you', '?']]))
