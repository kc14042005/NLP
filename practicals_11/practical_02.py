# Practical No. 2: NLTK Corpora, Conditional Frequency Distribution, POS Tagging, and Word Segmentation
# Install once:
# pip install --upgrade pip
# pip install nltk numpy gtts playsound SpeechRecognition pydub gensim spacy keras tensorflow pandas scikit-learn textdistance inltk
# python -m spacy download en_core_web_sm


# ==============================================================================
# Practical No. 2: NLTK Corpora, Conditional Frequency Distribution, POS Tagging, and Word Segmentation
# ==============================================================================

# ------------------------------------------------------------------------------
# a) Study of various Corpus - Brown, Inaugural, Reuters, udhr with methods like fileids, raw, words, sents, categories
# ------------------------------------------------------------------------------
def practical_02a():
    import nltk
    from nltk.corpus import brown

    nltk.download('brown')
    print('File ids of brown corpus\n', brown.fileids())
    ca01 = brown.words('ca01')
    print('\nca01 has following words:\n', ca01)
    print('\nca01 has', len(ca01), 'words')
    print('\n\nCategories or file in brown corpus:\n')
    print(brown.categories())
    print('\n\nStatistics for each text:\n')
    print('AvgWordLen\tAvgSentenceLen\tno.ofTimesEachWordAppearsOnAvg\t\tFileName')
    for fileid in brown.fileids():
        num_chars = len(brown.raw(fileid))
        num_words = len(brown.words(fileid))
        num_sents = len(brown.sents(fileid))
        num_vocab = len(set([w.lower() for w in brown.words(fileid)]))
        print(int(num_chars/num_words), '\t\t\t', int(num_words/num_sents), '\t\t\t', int(num_words/num_vocab), '\t\t\t', fileid)

# ------------------------------------------------------------------------------
# b) Create and use your own corpora (plaintext, categorical)
# ------------------------------------------------------------------------------
def practical_02b():
    import nltk
    from nltk.corpus import PlaintextCorpusReader

    corpus_root = 'C:/Users/kishan/Downloads/practicals_11'
    filelist = PlaintextCorpusReader(corpus_root, '.*')
    print('\n File list: \n')
    print(filelist.fileids())
    print(filelist.root)
    print('\n\nStatistics for each text:\n')
    print('AvgWordLen\tAvgSentenceLen\tno.ofTimesEachWordAppearsOnAvg\tFileName')
    for fileid in filelist.fileids():
        num_chars = len(filelist.raw(fileid))
        num_words = len(filelist.words(fileid))
        num_sents = len(filelist.sents(fileid))
        num_vocab = len(set([w.lower() for w in filelist.words(fileid)]))
        print(int(num_chars/num_words), '\t\t\t', int(num_words/num_sents), '\t\t\t', int(num_words/num_vocab), '\t\t', fileid)

# ------------------------------------------------------------------------------
# c) Study Conditional frequency distributions
# ------------------------------------------------------------------------------
def practical_02c():
    import nltk
    from nltk.corpus import brown, inaugural, udhr

    nltk.download('brown')
    nltk.download('inaugural')
    nltk.download('udhr')

    fd = nltk.ConditionalFreqDist(
        (genre, word)
        for genre in brown.categories()
        for word in brown.words(categories=genre))

    genre_word = [(genre, word)
                  for genre in ['news', 'romance']
                  for word in brown.words(categories=genre)]

    print(len(genre_word))
    print(genre_word[:4])
    print(genre_word[-4:])
    cfd = nltk.ConditionalFreqDist(genre_word)
    print(cfd)
    print(cfd.conditions())
    print(cfd['news'])
    print(cfd['romance'])
    print(list(cfd['romance']))

    cfd = nltk.ConditionalFreqDist(
        (target, fileid[:4])
        for fileid in inaugural.fileids()
        for w in inaugural.words(fileid)
        for target in ['america', 'citizen']
        if w.lower().startswith(target))

    languages = ['Chickasaw', 'English', 'German_Deutsch',
                 'Greenlandic_Inuktikut', 'Hungarian_Magyar', 'Ibibio_Efik']
    cfd = nltk.ConditionalFreqDist(
        (lang, len(word))
        for lang in languages
        for word in udhr.words(lang + '-Latin1'))

    cfd.tabulate(conditions=['English', 'German_Deutsch'],
                 samples=range(10), cumulative=True)

# ------------------------------------------------------------------------------
# d) Study of tagged corpora with methods like tagged_sents, tagged_words
# ------------------------------------------------------------------------------
def practical_02d():
    import nltk
    from nltk import tokenize

    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('words')

    para = "Hello! My name is mcc. Today you'll be learning NLTK."
    sents = tokenize.sent_tokenize(para)
    print("\nsentence tokenization\n===================\n", sents)
    print("\nword tokenization\n===================\n")
    for index in range(len(sents)):
        words = tokenize.word_tokenize(sents[index])
        print(words)

# ------------------------------------------------------------------------------
# e) Write a program to find the most frequent noun tags
# ------------------------------------------------------------------------------
def practical_02e():
    import nltk
    from collections import defaultdict

    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('averaged_perceptron_tagger_eng')

    text = nltk.word_tokenize("Nick likes to play football. Nick does not like to play cricket.")
    tagged = nltk.pos_tag(text)
    print(tagged)

    addNounWords = []
    count = 0
    for words in tagged:
        val = tagged[count][1]
        if val == 'NN' or val == 'NNS' or val == 'NNPS' or val == 'NNP':
            addNounWords.append(tagged[count][0])
        count += 1

    print(addNounWords)

    temp = defaultdict(int)
    for sub in addNounWords:
        for wrd in sub.split():
            temp[wrd] += 1

    res = max(temp, key=temp.get)
    print("Word with maximum frequency : " + str(res))

# ------------------------------------------------------------------------------
# f) Map Words to Properties Using Python Dictionaries
# ------------------------------------------------------------------------------
def practical_02f():
    thisdict = {
        "brand": "Ford",
        "model": "Mustang",
        "year": 1964
    }
    print(thisdict)
    print(thisdict["brand"])
    print(len(thisdict))
    print(type(thisdict))

# ------------------------------------------------------------------------------
# g) i) Study DefaultTagger
# ------------------------------------------------------------------------------
def practical_02g1():
    import nltk
    from nltk.tag import DefaultTagger
    from nltk.corpus import treebank

    nltk.download('treebank')

    exptagger = DefaultTagger('NN')
    testsentences = treebank.tagged_sents()[1000:]
    print(exptagger.evaluate(testsentences))

    exptagger = DefaultTagger('NN')
    print(exptagger.tag_sents([['Hi', ','], ['How', 'are', 'you', '?']]))

# ------------------------------------------------------------------------------
# g) ii) Study Regular expression tagger
# ------------------------------------------------------------------------------
def practical_02g2():
    import nltk
    from nltk.corpus import brown
    from nltk.tag import RegexpTagger

    nltk.download('brown')

    test_sent = brown.sents(categories='news')[0]
    regexp_tagger = RegexpTagger(
        [(r'^-?[0-9]+(.[0-9]+)?$', 'CD'),
         (r'(The|the|A|a|An|an)$', 'AT'),
         (r'.*able$', 'JJ'),
         (r'.*ness$', 'NN'),
         (r'.*ly$', 'RB'),
         (r'.*s$', 'NNS'),
         (r'.*ing$', 'VBG'),
         (r'.*ed$', 'VBD'),
         (r'.*', 'NN')
         ])
    print(regexp_tagger)
    print(regexp_tagger.tag(test_sent))

# ------------------------------------------------------------------------------
# g) iii) Study UnigramTagger
# ------------------------------------------------------------------------------
def practical_02g3():
    import nltk
    from nltk.tag import UnigramTagger
    from nltk.corpus import treebank

    nltk.download('treebank')

    train_sents = treebank.tagged_sents()[:10]
    tagger = UnigramTagger(train_sents)
    print(treebank.sents()[0])
    print('\n', tagger.tag(treebank.sents()[0]))
    tagger = UnigramTagger(model={'Pierre': 'NN'})
    print('\n', tagger.tag(treebank.sents()[0]))

# ------------------------------------------------------------------------------
# h) Find different words from a given plain text without any space by comparing with a corpus of words; find the score of words
# ------------------------------------------------------------------------------
def practical_02h():
    import re

    words = []
    testword = []
    ans = []

    print("MENU")
    print(" ")
    print(" 1 . Hash tag segmentation ")
    print(" 2 . URL segmentation ")
    print("enter the input choice for performing word segmentation")
    choice = int(input())

    if choice == 1:
        text = "#whatismyname"
        print("input with HashTag", text)
        pattern = re.compile(r"[^\w']")
        a = pattern.sub('', text)
    elif choice == 2:
        text = "www.whatismyname.com"
        print("input with URL", text)
        a = re.split(r'\s|(?<!\d)[,.](?!\d)', text)
        splitwords = ["www", "com", "in"]
        a = "".join([each for each in a if each not in splitwords])
    else:
        print("wrong choice...try again")
        return

    print(a)
    for each in a:
        testword.append(each)
    test_lenth = len(testword)

    with open('words.txt', 'r') as f:
        lines = f.readlines()
    words = [(e.strip()) for e in lines]
    words = [w for w in words if w]

    def Seg(a, lenth):
        ans = []
        for k in range(1, lenth + 1):
            if a[0:k] in words:
                print(a[0:k], "-appears in the corpus")
                ans.append(a[0:k])
                break
        if ans != []:
            g = max(ans, key=len)
            return g

    test_tot_itr = 0
    answer = []
    Score = 0
    N = 37
    M = 0
    C = 0

    while test_tot_itr < test_lenth:
        ans_words = Seg(a, test_lenth)
        if ans_words:
            test_itr = len(ans_words)
            answer.append(ans_words)
            a = a[test_itr:test_lenth]
            test_tot_itr += test_itr
        else:
            break

    Aft_Seg = " ".join([each for each in answer])
    print("output")
    print(" --------")
    print(Aft_Seg)

    C = len(answer)
    score = C * N / N
    print("Score", score)


# ==============================================================================
# Runner
# ==============================================================================

FUNCTIONS = [practical_02a, practical_02b, practical_02c, practical_02d, practical_02e, practical_02f, practical_02g1, practical_02g2, practical_02g3, practical_02h]


if __name__ == "__main__":
    for func in FUNCTIONS:
        print("\n--- " + func.__name__ + " ---")
        try:
            func()
        except Exception as e:
            print("Error:", e)
