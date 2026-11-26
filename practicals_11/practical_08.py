# Practical No. 8: Stemming and Lemmatization techniques
# Install once:
# pip install --upgrade pip
# pip install nltk numpy gtts playsound SpeechRecognition pydub gensim spacy keras tensorflow pandas scikit-learn textdistance inltk
# python -m spacy download en_core_web_sm


# ==============================================================================
# Practical No. 8: Stemming and Lemmatization techniques
# ==============================================================================

# ------------------------------------------------------------------------------
# a) PorterStemmer
# ------------------------------------------------------------------------------
def practical_08a():
    import nltk
    from nltk.stem import PorterStemmer

    word_stemmer = PorterStemmer()
    print(word_stemmer.stem('writing'))

# ------------------------------------------------------------------------------
# b) LancasterStemmer
# ------------------------------------------------------------------------------
def practical_08b():
    import nltk
    from nltk.stem import LancasterStemmer

    Lanc_stemmer = LancasterStemmer()
    print(Lanc_stemmer.stem('writing'))

# ------------------------------------------------------------------------------
# c) RegexpStemmer
# ------------------------------------------------------------------------------
def practical_08c():
    import nltk
    from nltk.stem import RegexpStemmer

    Reg_stemmer = RegexpStemmer('ing$|s$|e$|able$', min=4)
    print(Reg_stemmer.stem('writing'))

# ------------------------------------------------------------------------------
# d) SnowballStemmer
# ------------------------------------------------------------------------------
def practical_08d():
    import nltk
    from nltk.stem import SnowballStemmer

    english_stemmer = SnowballStemmer('english')
    print(english_stemmer.stem('writing'))

# ------------------------------------------------------------------------------
# e) WordNetLemmatizer
# ------------------------------------------------------------------------------
def practical_08e():
    import nltk
    from nltk.stem import WordNetLemmatizer

    nltk.download('wordnet')

    lemmatizer = WordNetLemmatizer()
    print("word :\tlemma")
    print("rocks :", lemmatizer.lemmatize("rocks"))
    print("corpora :", lemmatizer.lemmatize("corpora"))
    print("better :", lemmatizer.lemmatize("better", pos="a"))


# ==============================================================================
# Runner
# ==============================================================================

FUNCTIONS = [practical_08a, practical_08b, practical_08c, practical_08d, practical_08e]


if __name__ == "__main__":
    for func in FUNCTIONS:
        print("\n--- " + func.__name__ + " ---")
        try:
            func()
        except Exception as e:
            print("Error:", e)
