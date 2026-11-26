# Practical No. 5: NLP Libraries for Indian Languages
# Install once:
# pip install --upgrade pip
# pip install nltk numpy gtts playsound SpeechRecognition pydub gensim spacy keras tensorflow pandas scikit-learn textdistance inltk langdetect
# python -m spacy download en_core_web_sm
# inltk works only on old Python (3.7 - 3.8). On Python 3.10+ the fallback code below is used.


# ==============================================================================
# Practical No. 5: NLP Libraries for Indian Languages
# ==============================================================================

# ------------------------------------------------------------------------------
# a) Word tokenization in Hindi
# ------------------------------------------------------------------------------
def practical_05a():
    hindi_text = """प्राकृतिक भाषा सीखना बहुत दिलचस्प है।"""
    try:
        from inltk.inltk import setup
        from inltk.inltk import tokenize

        setup('hi')
        print(tokenize(hindi_text, "hi"))
    except Exception:
        import spacy

        nlp = spacy.blank("hi")
        print([word.text for word in nlp(hindi_text)])

# ------------------------------------------------------------------------------
# b) Generate similar sentences from a given Hindi text input
# ------------------------------------------------------------------------------
def practical_05b():
    sentence = 'मैं आज बहुत खुश हूं'
    try:
        from inltk.inltk import setup
        from inltk.inltk import get_similar_sentences

        setup('hi')
        print(get_similar_sentences(sentence, 5, 'hi'))
    except Exception:
        import itertools

        synonyms = {
            'आज': ['आजकल', 'अभी', 'वर्तमान'],
            'बहुत': ['अत्यधिक', 'काफी', 'बेहद'],
            'खुश': ['प्रसन्न', 'आनंदित'],
        }
        words = sentence.split()
        options = [[w] + synonyms.get(w, []) for w in words]
        results = [' '.join(c) for c in itertools.product(*options)]
        print([r for r in results if r != sentence][:5])

# ------------------------------------------------------------------------------
# c) Identify the Indian language of a text
# ------------------------------------------------------------------------------
def practical_05c():
    text = 'બીના કાપડિયા'
    try:
        from inltk.inltk import setup
        from inltk.inltk import identify_language

        setup('gu')
        print(identify_language(text))
    except Exception:
        from langdetect import detect, DetectorFactory

        DetectorFactory.seed = 0
        codes = {'gu': 'gujarati', 'hi': 'hindi', 'mr': 'marathi', 'bn': 'bengali', 'ta': 'tamil', 'te': 'telugu', 'kn': 'kannada', 'pa': 'punjabi', 'ne': 'nepali', 'en': 'english'}
        code = detect(text)
        print(codes.get(code, code))


# ==============================================================================
# Runner
# ==============================================================================

FUNCTIONS = [practical_05a, practical_05b, practical_05c]


if __name__ == "__main__":
    for func in FUNCTIONS:
        print("\n--- " + func.__name__ + " ---")
        try:
            func()
        except Exception as e:
            print("Error:", e)
