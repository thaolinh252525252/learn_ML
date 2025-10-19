from sklearn.feature_extraction import CountVectorizer

corpus = [
    "This is the best book I have ever read",
    "Reading books is the best way to gain knowledge",
    "Which book you prefer. This one or another one?",
    "Is this the book you love most?"
]
vectorizer = CountVectorizer()
data = vectorizer.fit_transform(corpus)
vocabulary = vectorizer.get_feature_name_out()
print("vocabulary:")
print(vocabulary)
result = vocabulary.toarray()

print("bag of words:")
print(result)