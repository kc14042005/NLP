# Practical No. 7: Finite State Automata, Context-Free Grammar, and Chart Parsing
# Install once:
# pip install --upgrade pip
# pip install nltk numpy gtts playsound SpeechRecognition pydub gensim spacy keras tensorflow pandas scikit-learn textdistance inltk
# python -m spacy download en_core_web_sm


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
# Runner
# ==============================================================================

FUNCTIONS = [practical_07a, practical_07b, practical_07c, practical_07d]


if __name__ == "__main__":
    for func in FUNCTIONS:
        print("\n--- " + func.__name__ + " ---")
        try:
            func()
        except Exception as e:
            print("Error:", e)
