# Practical No. 11: Multiword Expressions, Normalized Web Distance, Word Similarity, and Word Sense Disambiguation
# Install once:
# pip install --upgrade pip
# pip install nltk numpy gtts playsound SpeechRecognition pydub gensim spacy keras tensorflow pandas scikit-learn textdistance inltk
# python -m spacy download en_core_web_sm


# ==============================================================================
# Practical No. 11: Multiword Expressions, Normalized Web Distance, Word Similarity, and Word Sense Disambiguation
# ==============================================================================
# ------------------------------------------------------------------------------
# a) Multiword Expressions in NLP
# ------------------------------------------------------------------------------
def practical_11a():
    import nltk
    from nltk.tokenize import MWETokenizer
    from nltk import sent_tokenize, word_tokenize

    nltk.download('punkt')
    nltk.download('punkt_tab')

    s = '''Good cake cost Rs.1500\\kg in Mumbai. Please buy me one of them.\n\nThanks.'''
    mwe = MWETokenizer([('New', 'York'), ('Hong', 'Kong')], separator='_')
    for sent in sent_tokenize(s):
        print(mwe.tokenize(word_tokenize(sent)))

# ------------------------------------------------------------------------------
# b) Normalized Web Distance and Word Similarity
# ------------------------------------------------------------------------------
def practical_11b():
    import numpy as np
    import re
    import textdistance
    from sklearn.cluster import AgglomerativeClustering

    texts = [
        'Reliance supermarket', 'Reliance hypermarket', 'Reliance', 'Reliance', 'Reliance downtown', 'Relianc market',
        'Mumbai', 'Mumbai Hyper', 'Mumbai dxb', 'mumbai airport',
        'k.m trading', 'KM Trading', 'KM trade', 'K.M. Trading', 'KM.Trading'
    ]

    def normalize(text):
        return re.sub('[^a-z0-9]+', ' ', text.lower())

    def group_texts(texts, threshold=0.4):
        normalized_texts = np.array([normalize(text) for text in texts])
        distances = 1 - np.array([
            [textdistance.jaro_winkler(one, another) for one in normalized_texts]
            for another in normalized_texts
        ])
        clustering = AgglomerativeClustering(
            distance_threshold=threshold,
            metric="precomputed", linkage="complete", n_clusters=None
        ).fit(distances)
        centers = dict()
        for cluster_id in set(clustering.labels_):
            index = clustering.labels_ == cluster_id
            centrality = distances[:, index][index].sum(axis=1)
            centers[cluster_id] = normalized_texts[index][centrality.argmin()]
        return [centers[i] for i in clustering.labels_]

    print(group_texts(texts))

# ------------------------------------------------------------------------------
# c) Word Sense Disambiguation
# ------------------------------------------------------------------------------
def practical_11c():
    import nltk
    from nltk.corpus import wordnet as wn

    nltk.download('wordnet')

    def get_first_sense(word, pos=None):
        if pos:
            synsets = wn.synsets(word, pos)
        else:
            synsets = wn.synsets(word)
        return synsets[0]

    best_synset = get_first_sense('bank')
    print('%s: %s' % (best_synset.name(), best_synset.definition()))
    best_synset = get_first_sense('set', 'n')
    print('%s: %s' % (best_synset.name(), best_synset.definition()))
    best_synset = get_first_sense('set', 'v')
    print('%s: %s' % (best_synset.name(), best_synset.definition()))


# ==============================================================================
# Runner
# ==============================================================================

FUNCTIONS = [practical_11a, practical_11b, practical_11c]


if __name__ == "__main__":
    for func in FUNCTIONS:
        print("\n--- " + func.__name__ + " ---")
        try:
            func()
        except Exception as e:
            print("Error:", e)
