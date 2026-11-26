# Practical No. 1: Installation of NLTK and implementation of Text-to-Speech and Speech-to-Text conversion
# Install once:


# ==============================================================================
# Practical No. 1: Installation of NLTK and implementation of Text-to-Speech and Speech-to-Text conversion
# ==============================================================================

# a) Install NLTK: pip install --user -U nltk numpy

# ------------------------------------------------------------------------------
# b) Convert the given text to speech
# ------------------------------------------------------------------------------
def practical_01b():
    from gtts import gTTS
    from IPython.display import Audio, display

    mytext = "Welcome to Natural Language programming"
    language = "en"
    myobj = gTTS(text=mytext, lang=language, slow=False)
    myobj.save("myfile.mp3")
    print("Audio saved to myfile.mp3")
    # Display audio player in Colab notebook
    display(Audio("myfile.mp3", autoplay=True))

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
        print("Speech-to-Text output:")
        print(text)


# ==============================================================================
# Runner
# ==============================================================================

FUNCTIONS = [practical_01b, practical_01c]


if __name__ == "__main__":
    for func in FUNCTIONS:
        print("\n--- " + func.__name__ + " ---")
        try:
            func()
        except Exception as e:
            print("Error:", e)