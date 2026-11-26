# Practical No. 3: WordNet Dictionary, Synonyms, Antonyms, Lemmas, Hyponyms, Hypernyms, and Word Similarity
# Install once:
# pip install --upgrade pip
# pip install nltk numpy gtts playsound SpeechRecognition pydub gensim spacy keras tensorflow pandas scikit-learn textdistance inltk
# python -m spacy download en_core_web_sm


# ==============================================================================
# Practical No. 3: WordNet Dictionary, Synonyms, Antonyms, Lemmas, Hyponyms, Hypernyms, and Word Similarity
# ==============================================================================

# ------------------------------------------------------------------------------
# a) Study of WordNet Dictionary with methods as synsets, definitions, examples, antonyms
# ------------------------------------------------------------------------------
def practical_03a():
    import nltk
    from nltk.corpus import wordnet

    nltk.download('wordnet')
    nltk.download('omw-1.4')

    print(wordnet.synsets("computer"))
    print(wordnet.synset("computer.n.01").definition())
    print("Examples:", wordnet.synset("computer.n.01").examples())
    print(wordnet.lemma('buy.v.01.buy').antonyms())

# ------------------------------------------------------------------------------
# b) Study lemmas, hyponyms, hypernyms
# ------------------------------------------------------------------------------
def practical_03b():
    import nltk
    from nltk.corpus import wordnet

    nltk.download('wordnet')

    print(wordnet.synsets("computer"))
    print(wordnet.synset("computer.n.01").lemma_names())

    for e in wordnet.synsets("computer"):
        print(f'{e} --> {e.lemma_names()}')

    print(wordnet.synset('computer.n.01').lemmas())
    print(wordnet.lemma('computer.n.01.computing_device').synset())
    print(wordnet.lemma('computer.n.01.computing_device').name())

    syn = wordnet.synset('computer.n.01')
    print(syn.hyponyms)
    print([lemma.name() for synset in syn.hyponyms() for lemma in synset.lemmas()])

    vehicle = wordnet.synset('vehicle.n.01')
    car = wordnet.synset('car.n.01')
    print(car.lowest_common_hypernyms(vehicle))

# ------------------------------------------------------------------------------
# c) Find synonym and antonym of word "active" using WordNet
# ------------------------------------------------------------------------------
def practical_03c():
    import nltk
    from nltk.corpus import wordnet

    nltk.download('wordnet')

    print(wordnet.synsets("active"))
    print(wordnet.lemma('active.a.01.active').antonyms())

# ------------------------------------------------------------------------------
# d) Compare two nouns
# ------------------------------------------------------------------------------
def practical_03d():
    import nltk
    from nltk.corpus import wordnet

    nltk.download('wordnet')

    syn1 = wordnet.synsets('football')
    syn2 = wordnet.synsets('soccer')

    for s1 in syn1:
        for s2 in syn2:
            print("Path similarity of: ")
            print(s1, '(', s1.pos(), ')', '[', s1.definition(), ']')
            print(s2, '(', s2.pos(), ')', '[', s2.definition(), ']')
            print(" is", s1.path_similarity(s2))
            print()

# ------------------------------------------------------------------------------
# e) i) Handling stopwords using NLTK
# ------------------------------------------------------------------------------
def practical_03e1():
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize

    nltk.download('stopwords')
    nltk.download('punkt')
    nltk.download('punkt_tab')

    text = "Yashesh likes to play football, however he is not too fond of tennis."
    text_tokens = word_tokenize(text)
    tokens_without_sw = [word for word in text_tokens if not word in stopwords.words()]
    print(tokens_without_sw)

    all_stopwords = stopwords.words('english')
    all_stopwords.append('play')
    text_tokens = word_tokenize(text)
    tokens_without_sw = [word for word in text_tokens if not word in all_stopwords]
    print(tokens_without_sw)

    all_stopwords.remove('not')
    text_tokens = word_tokenize(text)
    tokens_without_sw = [word for word in text_tokens if not word in all_stopwords]
    print(tokens_without_sw)

# ------------------------------------------------------------------------------
# e) ii) Handling stopwords using Gensim
# ------------------------------------------------------------------------------
def practical_03e2():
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

# ------------------------------------------------------------------------------
# e) iii) Handling stopwords using spaCy
# ------------------------------------------------------------------------------
def practical_03e3():
    import spacy
    import nltk
    from nltk.tokenize import word_tokenize

    nltk.download('punkt')
    nltk.download('punkt_tab')

    sp = spacy.load('en_core_web_sm')

    all_stopwords = sp.Defaults.stop_words
    all_stopwords.add("play")

    text = "Yashesh likes to play football, however he is not too fond of tennis."
    text_tokens = word_tokenize(text)
    tokens_without_sw = [word for word in text_tokens if not word in all_stopwords]
    print(tokens_without_sw)

    all_stopwords.remove('not')
    tokens_without_sw = [word for word in text_tokens if not word in all_stopwords]
    print(tokens_without_sw)


# ==============================================================================
# Runner
# ==============================================================================

FUNCTIONS = [practical_03a, practical_03b, practical_03c, practical_03d, practical_03e1, practical_03e2, practical_03e3]


if __name__ == "__main__":
    for func in FUNCTIONS:
        print("\n--- " + func.__name__ + " ---")
        try:
            func()
        except Exception as e:
            print("Error:", e)
