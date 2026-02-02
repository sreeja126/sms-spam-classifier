import pickle

# Load model & vectorizer
with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

def predict_sms(text):
    text_tfidf = tfidf.transform([text])
    pred = model.predict(text_tfidf)[0]
    return "Spam" if pred == 1 else "Legit"

# Test
msg = "Congratulations! You won a free iPhone. Click now!"
print("Prediction:", predict_sms(msg))
