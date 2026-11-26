import gensim
import nltk
from nltk.tokenize import word_tokenize
from gensim.parsing.preprocessing import remove_stopwords, STOPWORDS

nltk.download('punkt')
nltk.download('punkt_tab')

text = "Yashesh likes to play football, however he is not too fond of tennis."
filtered_sentence = remove_stopwords(text)
print(filtered_sentence)

all_stopwords = gensim.parsing.preprocessing.STOPWORDS
print(all_stopwords)

all_stopwords_gensim = STOPWORDS.union(set(['likes', 'play']))
text_tokens = word_tokenize(text)
tokens_without_sw = [word for word in text_tokens if not word in all_stopwords_gensim]
print(tokens_without_sw)

sw_list = {"not"}
all_stopwords_gensim = STOPWORDS.difference(sw_list)
text_tokens = word_tokenize(text)
tokens_without_sw = [word for word in text_tokens if not word in all_stopwords_gensim]
print(tokens_without_sw)
