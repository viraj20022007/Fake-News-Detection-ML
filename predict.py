"""
predict.py
---------------------------------
Fake News Detection Prediction
---------------------------------
Loads the trained model
Loads the TF-IDF vectorizer
Predicts whether news is Fake or Real
"""

import joblib
from utils import clean_text

# -------------------------------------------------
# Load Model
# -------------------------------------------------

print("=" * 60)
print("           FAKE NEWS DETECTION")
print("=" * 60)

print("\nLoading trained model...")

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

print("✅ Model Loaded Successfully!")

# -------------------------------------------------
# Prediction Loop
# -------------------------------------------------

while True:

    print("\n" + "=" * 60)

    news = input(
        "Paste the COMPLETE news article\n"
        "(Headline + Article Body) for best accuracy:\n\n"
    )

    # Empty Input
    if news.strip() == "":
        print("⚠ Please enter some text.")
        continue

    # Short Input Warning
    if len(news.split()) < 30:
        print("\n⚠ Warning!")
        print("You entered only a short headline or a few words.")
        print("For the best prediction, paste the complete news article.\n")

    # Clean Text
    cleaned_news = clean_text(news)

    # TF-IDF Transformation
    vector = vectorizer.transform([cleaned_news])

    # Prediction
    prediction = model.predict(vector)

    print("\n" + "=" * 60)

    if prediction[0] == 0:
        print("Prediction : FAKE NEWS ❌")
        print("Result     : This article is likely fake.")
    else:
        print("Prediction : REAL NEWS ✅")
        print("Result     : This article is likely real.")

    print("=" * 60)

    choice = input("\nDo you want to check another news? (y/n): ")

    if choice.lower() != "y":
        break

print("\n==============================================")
print("Thank you for using Fake News Detection!")
print("==============================================")