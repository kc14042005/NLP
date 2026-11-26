# Practical No. 6: Part-of-Speech Tagging, Chunking, and Named Entity Recognition (NER)
# Install once:
# pip install --upgrade pip
# pip install nltk numpy gtts playsound SpeechRecognition pydub gensim spacy keras tensorflow pandas scikit-learn textdistance inltk
# python -m spacy download en_core_web_sm


# ==============================================================================
# Practical No. 6: Part-of-Speech Tagging, Chunking, and Named Entity Recognition (NER)
# ==============================================================================

# ------------------------------------------------------------------------------
# a) Sentence tokenization, word tokenization, POS tagging and chunking of user defined text
# ------------------------------------------------------------------------------
def practical_06a():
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

# ------------------------------------------------------------------------------
# b) Named Entity Recognition of user defined text
# ------------------------------------------------------------------------------
def practical_06b():
    import spacy

    nlp = spacy.load("en_core_web_sm")

    text = ("When Sebastian Thrun started working on self-driving cars at "
            "Google in 2007, few people outside of the company took him "
            "seriously. “I can tell you very senior CEOs of major American "
            "car companies would shake my hand and turn away because I wasn’t "
            "worth talking to,” said Thrun, in an interview with Recode earlier "
            "this week.")
    doc = nlp(text)

    print("Noun phrases:", [chunk.text for chunk in doc.noun_chunks])
    print("Verbs:", [token.lemma_ for token in doc if token.pos_ == "VERB"])
    for entity in doc.ents:
        print(entity.text, entity.label_)

# ------------------------------------------------------------------------------
# c) Named Entity Recognition with diagram using NLTK corpus - treebank
# ------------------------------------------------------------------------------
def practical_06c():
    import nltk
    from nltk.corpus import treebank_chunk

    nltk.download('treebank')

    print(treebank_chunk.tagged_sents()[0])
    print(treebank_chunk.chunked_sents()[0])
    treebank_chunk.chunked_sents()[0].draw()


# ==============================================================================
# Runner
# ==============================================================================

FUNCTIONS = [practical_06a, practical_06b, practical_06c]


if __name__ == "__main__":
    for func in FUNCTIONS:
        print("\n--- " + func.__name__ + " ---")
        try:
            func()
        except Exception as e:
            print("Error:", e)
