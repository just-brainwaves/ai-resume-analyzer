import joblib

# Load saved components
model = joblib.load("resume_model.pkl")
vectorizer = joblib.load("resume_vectorizer.pkl")
encoder = joblib.load("resume_encoder.pkl")

def predict_category(resume_text: str) -> str:
    X_new = vectorizer.transform([resume_text])
    pred_encoded = model.predict(X_new)
    pred_label = encoder.inverse_transform(pred_encoded)
    return pred_label[0]

# Example usage
if __name__ == "__main__":
    text = input("Paste resume text: ")
    print("Predicted Category:", predict_category(text))
