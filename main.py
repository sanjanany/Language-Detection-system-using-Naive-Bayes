import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv(r"D:\ML Project\sanjana ml\Language Detection.csv")

# Clean column names
df.columns = df.columns.str.strip().str.lower()

# Features and Labels
X = df['text']
y = df['language']

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# TF-IDF Vectorizer
# -----------------------------
vectorizer = TfidfVectorizer(
    analyzer='char',
    ngram_range=(1, 3),
    lowercase=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------------
# Train Model
# -----------------------------
model = MultinomialNB()

model.fit(X_train_vec, y_train)

# -----------------------------
# Accuracy
# -----------------------------
predictions = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# -----------------------------
# Interactive Testing
# -----------------------------
print("\nLanguage Detection System Ready!")
print("Type 'exit' to stop.\n")

while True:

    text = input("Enter text: ")

    # Exit condition
    if text.lower() == "exit":
        print("Program Stopped!")
        break

    # Empty input check
    if text.strip() == "":
        print("Please enter some text.")
        print("---------------------------")
        continue

    # Transform text
    text_vec = vectorizer.transform([text])

    # Predict language
    prediction = model.predict(text_vec)

    print("Detected Language:", prediction[0])
    print("---------------------------")