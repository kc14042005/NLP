# Practical No. 9: Naive Bayes Classifier for Text Classification
# Install once:
# pip install --upgrade pip
# pip install nltk numpy gtts playsound SpeechRecognition pydub gensim spacy keras tensorflow pandas scikit-learn textdistance inltk
# python -m spacy download en_core_web_sm


# ==============================================================================
# Practical No. 9: Naive Bayes Classifier for Text Classification
# ==============================================================================

# ------------------------------------------------------------------------------
# Implement Naive Bayes classifier
# ------------------------------------------------------------------------------
def practical_09():
    import re
    import pandas as pd
    import numpy as np
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem.porter import PorterStemmer
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

    nltk.download('stopwords')

    sms_data = pd.read_csv("spam.csv", encoding='latin-1')
    stemming = PorterStemmer()
    stop_set = set(stopwords.words('english'))
    corpus = []

    for i in range(0, len(sms_data)):
        s1 = re.sub('[^a-zA-Z]', repl=' ', string=sms_data['v2'][i])
        s1 = s1.lower()
        s1 = s1.split()
        s1 = [stemming.stem(word) for word in s1 if word not in stop_set]
        s1 = ' '.join(s1)
        corpus.append(s1)

    countvectorizer = CountVectorizer()
    x = countvectorizer.fit_transform(corpus).toarray()
    print(x)
    y = sms_data['v1'].values
    print(y)

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, stratify=y, random_state=2)

    multinomialnb = MultinomialNB()
    multinomialnb.fit(x_train, y_train)

    y_pred = multinomialnb.predict(x_test)
    print(y_pred)

    print(classification_report(y_test, y_pred))
    print("accuracy_score: ", accuracy_score(y_test, y_pred))


# ==============================================================================
# Runner
# ==============================================================================

FUNCTIONS = [practical_09]


if __name__ == "__main__":
    for func in FUNCTIONS:
        print("\n--- " + func.__name__ + " ---")
        try:
            func()
        except Exception as e:
            print("Error:", e)
