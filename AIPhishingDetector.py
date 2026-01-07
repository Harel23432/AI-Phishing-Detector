# AIPhyshingDetector.py
# A local phishing detection tool using ML and rule-based logic.
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# -----------------------------
# 1. Training Data (Balanced)
# -----------------------------

# Sample safe messages

SAFE_MESSAGES = [
    "hey are we meeting later",
    "you got the job",
    "happy birthday",
    "see you tomorrow",
    "let's grab lunch",
    "call me when free",
    "thanks for your help",
    "can you send the book",
    "send the notes",
    "are you home yet",
    "good luck on the exam"
]

# Sample phishing messages

PHISHING_MESSAGES = [
    "urgent verify your account",
    "you won $1000 click now",
    "reset your password immediately",
    "bank alert suspicious activity",
    "confirm your identity now",
    "limited time offer act fast",
    "your account will be locked",
    "payment failed update info",
    "click link to secure account",
    "security alert from bank"
]

texts = SAFE_MESSAGES + PHISHING_MESSAGES
labels = [0] * len(SAFE_MESSAGES) + [1] * len(PHISHING_MESSAGES)

# -----------------------------
# 2. Train ML Model
# -----------------------------

# turns raw text (like emails) into numbers the ML model can understand

vectorizer = TfidfVectorizer(
    lowercase=True, # convert all text to lowercase
    stop_words="english", # remove common words like "the", "is", etc.
    ngram_range=(1, 2) # consider single words and pairs of words
)

X = vectorizer.fit_transform(texts) # learns the vocabulary from your training data, and then transforms it intoa numerical format

model = LogisticRegression() # creates a linear classifier (making a line between safe and phishing messages)
model.fit(X, labels) # trains the model on the training data

print(" Model trained successfully.")

# -----------------------------
# 3. Model Evaluation
# -----------------------------

def evaluate_model():
    X_eval = vectorizer.transform(texts) # converts each message in texts into the TF-IDF vector, same as during training
    preds = model.predict(X_eval) # gets the model's predictions on the training data

    print("\n Model Evaluation (Training Data)")
    print(classification_report(labels, preds, target_names=["SAFE", "PHISHING"]))

    cm = confusion_matrix(labels, preds) # computes the confusion matrix
    tn, fp, fn, tp = cm.ravel() # unpacks the confusion matrix values

    print("Confusion Matrix:")
    print(cm)
    print(f"False Positive Rate: {fp / (fp + tn):.2f}")
    print(f"False Negative Rate: {fn / (fn + tp):.2f}")

evaluate_model() # runs the evaluation function

# -----------------------------
# 4. Hybrid Detection Logic
# -----------------------------

# keywords indicating safe context

SAFE_KEYWORDS = {
    "book", "notes", "homework", "class", "lunch", "meeting",
    "tomorrow", "later", "call", "text", "send", "home"
}

# keywords indicating phishing context

PHISHING_KEYWORDS = {
    "account", "verify", "bank", "password", "click",
    "urgent", "money", "payment", "locked", "security"
}

PHISHING_THRESHOLD = 0.85
# anything in between is "SUSPICIOUS"
SAFE_THRESHOLD = 0.40

def analyze_message(message: str): # returns (label, probability, reasons)
    msg = message.lower() # case insensitivity 

    # Rule-based SAFE override
    if any(w in msg for w in SAFE_KEYWORDS) and not any(w in msg for w in PHISHING_KEYWORDS):
        return "SAFE", 0.05, ["benign context"] # if any safe keywords are present and no phishing keywords, label as SAFE

    vec = vectorizer.transform([message]) # convert message to TF-IDF vector
    prob = model.predict_proba(vec)[0][1] # get phishing probability

    if prob >= PHISHING_THRESHOLD:
        label = "PHISHING"
    elif prob <= SAFE_THRESHOLD:
        label = "SAFE"
    else:
        label = "SUSPICIOUS"

    # Explainability (top contributing words)
    feature_names = vectorizer.get_feature_names_out() # list of all words/phrases your vectorizer learned during training
    weights = model.coef_[0] # contains the logistic regression weights for each word/phrase
    word_scores = vec.toarray()[0] * weights #the TF-IDF vector for your input message
    top_indices = np.argsort(word_scores)[-3:][::-1]
    reasons = [feature_names[i] for i in top_indices if word_scores[i] > 0]

    return label, prob, reasons # label = PHISHING/SAFE/SUSPICIOUS, prob = phishing probability, reasons = top contributing words

# -----------------------------
# 5. CLI Interface
# -----------------------------

print("\n PhishGuard Local Detector (FINAL)")
print("Type a message to analyze or 'exit' to quit\n")

while True:
    message = input("Message> ").strip()
    if message.lower() == "exit":
        break
    if not message:
        continue

    label, confidence, reasons = analyze_message(message)

    print(f"{label} | confidence={confidence:.2f}")
    if reasons:
        print("Reason keywords:", ", ".join(reasons))
    print()