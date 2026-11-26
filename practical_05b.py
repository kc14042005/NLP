from inltk.inltk import setup
from inltk.inltk import get_similar_sentences

setup('hi')
output = get_similar_sentences('मैं आज बहुत खुश हूं', 5, 'hi')
print(output)
