from inltk.inltk import setup
from inltk.inltk import tokenize

setup('hi')
hindi_text = """प्राकृतिक भाषा सीखना बहुत दिलचस्प है।"""
print(tokenize(hindi_text, "hi"))
