# Practical No. 4: Text Tokenization using Python, Regular Expressions, NLTK, spaCy, Keras, and Gensim
# Install once:
# pip install --upgrade pip
# pip install nltk numpy gtts playsound SpeechRecognition pydub gensim spacy keras tensorflow pandas scikit-learn textdistance inltk
# python -m spacy download en_core_web_sm


# ==============================================================================
# Practical No. 4: Text Tokenization using Python, Regular Expressions, NLTK, spaCy, Keras, and Gensim
# ==============================================================================

# ------------------------------------------------------------------------------
# a) Tokenization using Python's split() function
# ------------------------------------------------------------------------------
def practical_04a():
    text = """ This tool is an a beta stage. Alexa developers can use Get Metrics API to seamlessly analyse metric. It also supports custom skill model, prebuilt Flash Briefing model, and the Smart Home Skill API. You can use this tool for creation of monitors, alarms, and dashboards that spotlight changes. The release of these three tools will enable developers to create visual rich skills for Alexa devices with screens. Amazon describes these tools as the collection of tech and tools for creating visually rich and interactive voice experiences. """
    data = text.split('.')
    for i in data:
        print(i)

# ------------------------------------------------------------------------------
# b) Tokenization using Regular Expressions (RegEx)
# ------------------------------------------------------------------------------
def practical_04b():
    import nltk
    from nltk.tokenize import RegexpTokenizer

    tk = RegexpTokenizer(r'\s+', gaps=True)
    str = "I love to study Natural Language Processing in Python"
    tokens = tk.tokenize(str)
    print(tokens)

# ------------------------------------------------------------------------------
# c) Tokenization using NLTK
# ------------------------------------------------------------------------------
def practical_04c():
    import nltk
    from nltk.tokenize import word_tokenize

    nltk.download('punkt')
    nltk.download('punkt_tab')

    str = "I love to study Natural Language Processing in Python"
    print(word_tokenize(str))

# ------------------------------------------------------------------------------
# d) Tokenization using the spaCy library
# ------------------------------------------------------------------------------
def practical_04d():
    import spacy

    nlp = spacy.blank("en")
    str = "I love to study Natural Language Processing in Python"
    doc = nlp(str)
    words = [word.text for word in doc]
    print(words)

# ------------------------------------------------------------------------------
# e) Tokenization using Keras
# ------------------------------------------------------------------------------
def practical_04e():
    try:
        from keras.preprocessing.text import text_to_word_sequence
    except ImportError:
        from keras.src.legacy.preprocessing.text import text_to_word_sequence

    str = "I love to study Natural Language Processing in Python"
    tokens = text_to_word_sequence(str)
    print(tokens)

# ------------------------------------------------------------------------------
# f) Tokenization using Gensim
# ------------------------------------------------------------------------------
def practical_04f():
    from gensim.utils import tokenize

    str = "I love to study Natural Language Processing in Python"
    print(list(tokenize(str)))


# ==============================================================================
# Runner
# ==============================================================================

FUNCTIONS = [practical_04a, practical_04b, practical_04c, practical_04d, practical_04e, practical_04f]


if __name__ == "__main__":
    for func in FUNCTIONS:
        print("\n--- " + func.__name__ + " ---")
        try:
            func()
        except Exception as e:
            print("Error:", e)
