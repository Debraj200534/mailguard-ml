import os
import re
import sqlite3
import pickle
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

app = Flask(__name__)
DB_PATH = "database.db"
MODEL_PATH = "spam_model.pkl"

# ==========================================
# 1. SQLITE DATABASE SETUP
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            input_label TEXT NOT NULL,
            verdict TEXT NOT NULL,
            category TEXT NOT NULL,
            confidence REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()

# ==========================================
# 2. MACHINE LEARNING MODEL (TF-IDF + NAIVE BAYES)
# ==========================================
TRAINING_DATA = [
    # College / Academic
    ("Final semester exam schedule published on student portal university department", "College / Academic"),
    ("Dear students submit your project report and assignment before deadline professor", "College / Academic"),
    ("College library notice academic calendar registration fee university.edu", "College / Academic"),
    ("Lab viva timetable computer science department faculty notice semester", "College / Academic"),
    ("Scholarship form verification registrar office campus attendance notice", "College / Academic"),

    # Company / Corporate
    ("Interview invitation for software engineer intern position HR recruiting team", "Company / Corporate"),
    ("Please find attached the quarterly invoice and project meeting agenda regards", "Company / Corporate"),
    ("Welcome to onboarding team sync scheduled on Zoom corporate HR department", "Company / Corporate"),
    ("Your job application has been shortlisted resume review talent acquisition", "Company / Corporate"),
    ("Client deliverable update sprint review pull request repository manager", "Company / Corporate"),

    # Personal / Genuine
    ("Hey are we still meeting for dinner tonight let me know when you reach", "Personal"),
    ("Happy birthday hope you have a wonderful day ahead see you this weekend", "Personal"),
    ("Hi mom I reached safely will call you in the evening after class", "Personal"),
    ("Can you send me the notes from yesterday lecture thanks a lot", "Personal"),
    ("Attached are the photos from our trip last week let us catch up soon", "Personal"),

    # Spam / Advertisement
    ("URGENT congratulations claim your free gift card 90 percent off limited time offer", "Advertisement / Spam"),
    ("Win cash prize lottery winner click here now exclusive promo discount sale", "Advertisement / Spam"),
    ("Buy cheap crypto investment guaranteed 500 percent profit act now unsubscribe", "Advertisement / Spam"),
    ("Flash sale 80% discount mega clearance shop now free coupon code advertisement", "Advertisement / Spam"),
    ("Earn money fast work from home $5000 per week no experience click link", "Advertisement / Spam"),

    # Phishing / Scam
    ("Your bank account has been suspended verify your password immediately click link", "Phishing / Scam"),
    ("Security alert unauthorized login confirm your credit card PIN now to avoid lock", "Phishing / Scam"),
    ("Claim your tax refund enter your social security and bank details urgently", "Phishing / Scam"),
    ("Verify your email account immediately or your mailbox will be deleted today", "Phishing / Scam"),
    ("Update your payment method http://secure-login-verify.xyz/bank urgent action", "Phishing / Scam"),
]

def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)

    texts = [item[0] for item in TRAINING_DATA]
    labels = [item[1] for item in TRAINING_DATA]

    # Real ML Pipeline: TF-IDF Vectorizer + Multinomial Naive Bayes
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2),norm=None)),
        ("clf", MultinomialNB(alpha=0.05))
    ])
    pipeline.fit(texts, labels)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    return pipeline

model = load_or_train_model()
init_db()

# ==========================================
# 3. ROUTES & API ENDPOINTS
# ==========================================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/scan", methods=["POST"])
def scan():
    data = request.get_json()
    text = data.get("content", "").strip()
    label = data.get("label", "Email Scan").strip()

    if not text:
        return jsonify({"error": "No content provided"}), 400

    # ML Prediction & Probabilities
    predicted_category = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    classes = model.classes_
    confidence = round(float(max(probabilities)) * 100, 1)

    # Determine Verdict (GENUINE vs SPAM)
    is_spam = predicted_category in ["Advertisement / Spam", "Phishing / Scam"]
    verdict = "SPAM" if is_spam else "GENUINE"

    # Extract top contributing keywords using TF-IDF
    vectorizer = model.named_steps["tfidf"]
    tfidf_matrix = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    scores = tfidf_matrix.toarray()[0]
    top_indices = scores.argsort()[-4:][::-1]
    top_words = [feature_names[i] for i in top_indices if scores[i] > 0]

    reasons = [
        f"ML Model (TF-IDF + Naive Bayes) classified this as '{predicted_category}'.",
        f"Top weighted keywords detected: {', '.join(top_words) if top_words else 'General text pattern'}."
    ]
    if re.search(r"\.(xyz|top|click|tk|gq)", text.lower()):
        reasons.append("Suspicious top-level domain extension detected in text/URL.")

    summary = (
        f"Flagged as {predicted_category} with {confidence}% ML confidence. Exercise caution before clicking links."
        if is_spam
        else f"Classified as a genuine {predicted_category} message with {confidence}% ML confidence."
    )

    # Save to SQLite Database
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO scan_history (timestamp, input_label, verdict, category, confidence) VALUES (?, ?, ?, ?, ?)",
        (timestamp, label[:50], verdict, predicted_category, confidence)
    )
    conn.commit()
    conn.close()

    return jsonify({
        "verdict": verdict,
        "category": predicted_category,
        "confidence": confidence,
        "summary": summary,
        "reasons": reasons
    })

@app.route("/api/history", methods=["GET"])
def get_history():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM scan_history ORDER BY id DESC LIMIT 20")
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return jsonify(rows)

@app.route("/api/history", methods=["DELETE"])
def clear_history():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM scan_history")
    conn.commit()
    conn.close()
    return jsonify({"status": "cleared"})

if __name__ == "__main__":
    init_db()
    print("Server running! Open http://127.0.0.1:5000 in your browser.")
    app.run(debug=True)
