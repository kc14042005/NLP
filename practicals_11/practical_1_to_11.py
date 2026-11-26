





































































# Practical No. 1 - 11 : Natural Language Processing (MSc-IT Part II Semester III)
# Install once:
# pip install --upgrade pip
# pip install nltk numpy gtts playsound SpeechRecognition pydub gensim spacy keras tensorflow pandas scikit-learn textdistance inltk
# python -m spacy download en_core_web_sm
# Run: python practical_1_to_11.py  -> enter practical number (1-11) or 0 for all



# ==============================================================================
# Practical No. 1: Installation of NLTK and implementation of Text-to-Speech and Speech-to-Text conversion
# ==============================================================================

# a) Install NLTK: pip install --user -U nltk numpy

# ------------------------------------------------------------------------------
# b) Convert the given text to speech
# ------------------------------------------------------------------------------
def practical_01b():
    from playsound import playsound
    from gtts import gTTS

    mytext = "Welcome to Natural Language programming"
    language = "en"
    myobj = gTTS(text=mytext, lang=language, slow=False)
    myobj.save("myfile.mp3")
    playsound("myfile.mp3")

# ------------------------------------------------------------------------------
# c) Convert audio file Speech to Text
# ------------------------------------------------------------------------------
def practical_01c():
    import speech_recognition as sr

    filename = "male.wav"
    r = sr.Recognizer()
    with sr.AudioFile(filename) as source:
        audio_data = r.record(source)
        text = r.recognize_google(audio_data)
        print(text)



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

    corpus_root = 'D:/2020/NLP/Practical/uni'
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
# Practical No. 5: NLP Libraries for Indian Languages
# ==============================================================================

# ------------------------------------------------------------------------------
# a) Word tokenization in Hindi
# ------------------------------------------------------------------------------
def practical_05a():
    from inltk.inltk import setup
    from inltk.inltk import tokenize

    setup('hi')
    hindi_text = """प्राकृतिक भाषा सीखना बहुत दिलचस्प है।"""
    print(tokenize(hindi_text, "hi"))

# ------------------------------------------------------------------------------
# b) Generate similar sentences from a given Hindi text input
# ------------------------------------------------------------------------------
def practical_05b():
    from inltk.inltk import setup
    from inltk.inltk import get_similar_sentences

    setup('hi')
    output = get_similar_sentences('मैं आज बहुत खुश हूं', 5, 'hi')
    print(output)

# ------------------------------------------------------------------------------
# c) Identify the Indian language of a text
# ------------------------------------------------------------------------------
def practical_05c():
    from inltk.inltk import setup
    from inltk.inltk import identify_language

    setup('gu')
    print(identify_language('બીના કાપડિયા'))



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
# Practical No. 7: Finite State Automata, Context-Free Grammar, and Chart Parsing
# ==============================================================================

# ------------------------------------------------------------------------------
# a) Define grammar using NLTK and analyze a sentence
# ------------------------------------------------------------------------------
def practical_07a():
    import nltk
    from nltk import tokenize

    nltk.download('punkt')
    nltk.download('punkt_tab')

    grammar1 = nltk.CFG.fromstring("""
    S -> VP
    VP -> VP NP
    NP -> Det NP
    Det -> 'that'
    NP -> singular Noun
    NP -> 'flight'
    VP -> 'Book'
    """)

    sentence = "Book that flight"
    all_tokens = tokenize.word_tokenize(sentence)
    print(all_tokens)

    parser = nltk.ChartParser(grammar1)
    for tree in parser.parse(all_tokens):
        print(tree)
        tree.draw()

# ------------------------------------------------------------------------------
# b) Accept the input string with Finite Automaton: 101+
# ------------------------------------------------------------------------------
def practical_07b():
    def FA(s):
        if len(s) < 3:
            return "Rejected"
        if s[0] == '1':
            if s[1] == '0':
                if s[2] == '1':
                    for i in range(3, len(s)):
                        if s[i] != '1':
                            return "Rejected"
                    return "Accepted"
                return "Rejected"
            return "Rejected"
        return "Rejected"

    inputs = ['1', '10101', '101', '10111', '01010', '100', '', '10111101', '1011111']
    for i in inputs:
        print(FA(i))

# ------------------------------------------------------------------------------
# c) Accept the input string with Finite Automaton: (a+b)*bba
# ------------------------------------------------------------------------------
def practical_07c():
    def FA(s):
        size = 0
        for i in s:
            if i == 'a' or i == 'b':
                size += 1
            else:
                return "Rejected"
        if size >= 3:
            if s[size-3] == 'b':
                if s[size-2] == 'b':
                    if s[size-1] == 'a':
                        return "Accepted"
                    return "Rejected"
                return "Rejected"
            return "Rejected"
        return "Rejected"

    inputs = ['bba', 'ababbba', 'abba', 'abb', 'baba', 'bbb', '']
    for i in inputs:
        print(FA(i))

# ------------------------------------------------------------------------------
# d) Deductive Chart Parsing using context free grammar
# ------------------------------------------------------------------------------
def practical_07d():
    import nltk
    from nltk import tokenize

    nltk.download('punkt')
    nltk.download('punkt_tab')

    grammar1 = nltk.CFG.fromstring("""
    S -> NP VP
    PP -> P NP
    NP -> Det N | Det N PP | 'I'
    VP -> V NP | VP PP
    Det -> 'a' | 'my'
    N -> 'bird' | 'balcony'
    V -> 'saw'
    P -> 'in'
    """)

    sentence = "I saw a bird in my balcony"
    all_tokens = tokenize.word_tokenize(sentence)
    print(all_tokens)

    parser = nltk.ChartParser(grammar1)
    for tree in parser.parse(all_tokens):
        print(tree)
        tree.draw()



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
# Practical No. 10: Speech Tagging, Statistical Parsing, Probabilistic Parsing, and Malt Parsing
# ==============================================================================

# ------------------------------------------------------------------------------
# a) ii) Speech tagging using NLTK
# ------------------------------------------------------------------------------
def practical_10a2():
    import nltk
    from nltk.corpus import state_union
    from nltk.tokenize import PunktSentenceTokenizer

    nltk.download('state_union')
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('averaged_perceptron_tagger_eng')

    train_text = state_union.raw("2005-GWBush.txt")
    sample_text = state_union.raw("2006-GWBush.txt")

    custom_sent_tokenizer = PunktSentenceTokenizer(train_text)
    tokenized = custom_sent_tokenizer.tokenize(sample_text)

    def process_content():
        try:
            for i in tokenized[:2]:
                words = nltk.word_tokenize(i)
                tagged = nltk.pos_tag(words)
                print(tagged)
        except Exception as e:
            print(str(e))

    process_content()

# ------------------------------------------------------------------------------
# b) i) Statistical parsing: usage of Give and Gave in the Penn Treebank sample
# ------------------------------------------------------------------------------
def practical_10b1():
    import nltk
    import nltk.parse.viterbi
    import nltk.parse.pchart

    nltk.download('treebank')

    def give(t):
        return t.label() == 'VP' and len(t) > 2 and t[1].label() == 'NP'\
            and (t[2].label() == 'PP-DTV' or t[2].label() == 'NP')\
            and ('give' in t[0].leaves() or 'gave' in t[0].leaves())

    def sent(t):
        return ' '.join(token for token in t.leaves() if token[0] not in '*-0')

    def print_node(t, width):
        output = "%s %s: %s / %s: %s" %\
            (sent(t[0]), t[1].label(), sent(t[1]), t[2].label(), sent(t[2]))
        if len(output) > width:
            output = output[:width] + "..."
        print(output)

    for tree in nltk.corpus.treebank.parsed_sents():
        for t in tree.subtrees(give):
            print_node(t, 72)

# ------------------------------------------------------------------------------
# b) ii) Probabilistic parser
# ------------------------------------------------------------------------------
def practical_10b2():
    import nltk
    from nltk import PCFG

    grammar = PCFG.fromstring('''
    NP -> NNS [0.5] | JJ NNS [0.3] | NP CC NP [0.2]
    NNS -> "men" [0.1] | "women" [0.2] | "children" [0.3] | NNS CC NNS [0.4]
    JJ -> "old" [0.4] | "young" [0.6]
    CC -> "and" [0.9] | "or" [0.1]
    ''')

    print(grammar)

    viterbi_parser = nltk.ViterbiParser(grammar)
    token = "old men and women".split()
    obj = viterbi_parser.parse(token)

    print("Output: ")
    for x in obj:
        print(x)

# ------------------------------------------------------------------------------
# c) Malt parsing
# ------------------------------------------------------------------------------
def practical_10c():
    from nltk.parse import malt

    mp = malt.MaltParser('maltparser-1.7.2', 'engmalt.linear-1.7.mco')
    t = mp.parse_one('I saw a bird from my window.'.split()).tree()
    print(t)
    t.draw()

# ------------------------------------------------------------------------------
# a) i) Speech tagging using spaCy
# ------------------------------------------------------------------------------
def practical_10a1():
    import spacy
    from spacy import displacy

    sp = spacy.load('en_core_web_sm')

    sen = sp(u"I like to play football. I hated it in my childhood though")
    print(sen.text)
    print(sen[7].pos_)
    print(sen[7].tag_)
    print(spacy.explain(sen[7].tag_))

    for word in sen:
        print(f'{word.text:{12}} {word.pos_:{10}} {word.tag_:{8}} {spacy.explain(word.tag_)}')

    sen = sp(u'Can you google it?')
    word = sen[2]
    print(f'{word.text:{12}} {word.pos_:{10}} {word.tag_:{8}} {spacy.explain(word.tag_)}')

    sen = sp(u'Can you search it on google?')
    word = sen[5]
    print(f'{word.text:{12}} {word.pos_:{10}} {word.tag_:{8}} {spacy.explain(word.tag_)}')

    sen = sp(u"I like to play football. I hated it in my childhood though")
    num_pos = sen.count_by(spacy.attrs.POS)
    for k, v in sorted(num_pos.items()):
        print(f'{k}. {sen.vocab[k].text:{8}}: {v}')

    displacy.serve(sen, style='dep', options={'distance': 120})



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

PRACTICALS = {
    1: [practical_01b, practical_01c],
    2: [practical_02a, practical_02b, practical_02c, practical_02d, practical_02e, practical_02f, practical_02g1, practical_02g2, practical_02g3, practical_02h],
    3: [practical_03a, practical_03b, practical_03c, practical_03d, practical_03e1, practical_03e2, practical_03e3],
    4: [practical_04a, practical_04b, practical_04c, practical_04d, practical_04e, practical_04f],
    5: [practical_05a, practical_05b, practical_05c],
    6: [practical_06a, practical_06b, practical_06c],
    7: [practical_07a, practical_07b, practical_07c, practical_07d],
    8: [practical_08a, practical_08b, practical_08c, practical_08d, practical_08e],
    9: [practical_09],
    10: [practical_10a2, practical_10b1, practical_10b2, practical_10c, practical_10a1],
    11: [practical_11a, practical_11b, practical_11c],
}


def run(number):
    print("\n" + "=" * 20, "Practical", number, "=" * 20)
    for func in PRACTICALS[number]:
        print("\n--- " + func.__name__ + " ---")
        try:
            func()
        except Exception as e:
            print("Error:", e)


if __name__ == "__main__":
    choice = int(input("Enter practical number (1-11), 0 for all: "))
    if choice == 0:
        for number in PRACTICALS:
            run(number)
    else:
        run(choice)
