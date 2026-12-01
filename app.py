from flask import Flask, render_template, request, redirect, url_for, flash, send_file
import pandas as pd, os, io, re, sqlite3, joblib
from datetime import datetime
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import plotly.express as px
import plotly
import json

app = Flask(__name__)
app.secret_key = "replace-this-secret-key"
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model.joblib")
DB_PATH = os.path.join(BASE, "history.db")
UPLOAD_DIR = os.path.join(BASE, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

TRAINING_DATA = [

    # VERY POSITIVE
    ("Absolutely amazing experience", "Very Positive"),
    ("I love this product so much", "Very Positive"),
    ("Best purchase of my life", "Very Positive"),
    ("Excellent amazing fantastic", "Very Positive"),
    ("I am extremely satisfied", "Very Positive"),
    ("Wonderful brilliant outstanding", "Very Positive"),
    ("This is perfect", "Very Positive"),
    ("Superb quality and service", "Very Positive"),
    ("I cannot recommend this enough", "Very Positive"),
    ("This exceeded all my expectations", "Very Positive"),

    # POSITIVE
    ("This product is good", "Positive"),
    ("I like this product", "Positive"),
    ("Good quality and service", "Positive"),
    ("Happy with the purchase", "Positive"),
    ("Nice product", "Positive"),
    ("It works well", "Positive"),
    ("Pretty good experience", "Positive"),
    ("I would recommend this", "Positive"),
    ("The service was helpful", "Positive"),
    ("The product is useful", "Positive"),

    # NEUTRAL
    ("The product arrived today", "Neutral"),
    ("This product is average", "Neutral"),
    ("Nothing special", "Neutral"),
    ("It is okay", "Neutral"),
    ("The product has three features", "Neutral"),
    ("I have no opinion", "Neutral"),
    ("The package was delivered", "Neutral"),
    ("It works as expected", "Neutral"),
    ("The color is blue", "Neutral"),
    ("This is a standard product", "Neutral"),

    # NEGATIVE
    ("I am disappointed", "Negative"),
    ("The product is not good", "Negative"),
    ("Poor customer service", "Negative"),
    ("I don't like this", "Negative"),
    ("This product is disappointing", "Negative"),
    ("The quality is bad", "Negative"),
    ("Not worth buying", "Negative"),
    ("It doesn't work properly", "Negative"),
    ("I regret this purchase", "Negative"),
    ("Unhappy with the service", "Negative"),

    # VERY NEGATIVE
    ("Absolutely terrible experience", "Very Negative"),
    ("I hate this product", "Very Negative"),
    ("Worst purchase ever", "Very Negative"),
    ("Completely horrible and useless", "Very Negative"),
    ("This is a disaster", "Very Negative"),
    ("Extremely disappointed and angry", "Very Negative"),
    ("Awful terrible horrible", "Very Negative"),
    ("Never buy this product", "Very Negative"),
    ("This product is completely broken", "Very Negative"),
    ("I am furious about this", "Very Negative"),
]
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def build_model():

    X = [x for x, y in TRAINING_DATA]
    y = [y for x, y in TRAINING_DATA]

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=clean_text,
                ngram_range=(1, 2)
            )
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced"
            )
        )
    ])

    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)

    return model

model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else build_model()

def db():
    con=sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS history
    (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT, sentiment TEXT, confidence REAL, created TEXT)""")
    con.commit()
    return con

def analyze(text, save=True):
    prediction=model.predict([text])[0]
    probs=model.predict_proba([text])[0]
    confidence=float(max(probs))
    if save:
        con=db()
        con.execute("INSERT INTO history(text,sentiment,confidence,created) VALUES(?,?,?,?)",
                    (text,prediction,confidence,datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        con.commit(); con.close()
    return prediction, confidence, dict(zip(model.classes_, [float(x) for x in probs]))

def get_history():
    con=db()
    rows=con.execute("SELECT id,text,sentiment,confidence,created FROM history ORDER BY id DESC").fetchall()
    con.close()
    return rows

def sentiment_counts(data):
    return data["Sentiment"].value_counts().to_dict() if not data.empty else {}

@app.route("/")
def dashboard():
    hist=get_history()
    counts={}
    for row in hist: counts[row[2]]=counts.get(row[2],0)+1
    total=len(hist)
    recent=hist[:8]
    return render_template("index.html", total=total, counts=counts, recent=recent)

@app.route("/analyzer", methods=["GET","POST"])
def analyzer():
    result=None
    if request.method=="POST":
        text=request.form.get("text","").strip()
        if text:
            pred,conf,probs=analyze(text)
            result={"text":text,"sentiment":pred,"confidence":conf,"probs":probs}
        else: flash("Please enter text to analyze.")
    return render_template("analyzer.html", result=result)

@app.route("/dataset", methods=["GET", "POST"])
def dataset():
    results = None

    if request.method == "POST":
        file = request.files.get("file")

        if not file or not file.filename:
            flash("Please select a CSV file.")

        else:
            try:
                df = pd.read_csv(file)

                if df.empty or len(df.columns) == 0:
                    flash("The uploaded CSV is empty.")

                else:
                    # Use the first column as text
                    text_column = df.columns[0]

                    texts = df[text_column].fillna("").astype(str)

                    predictions = []
                    confidences = []

                    # Analyze each row and SAVE it to history
                    for text in texts:

                        if text.strip():

                            prediction, confidence, probabilities = analyze(
                                text,
                                save=True
                            )

                        else:

                            prediction = "Neutral"
                            confidence = 0.0

                        predictions.append(prediction)
                        confidences.append(confidence)

                    # Add prediction columns
                    df["Sentiment"] = predictions
                    df["Confidence"] = confidences

                    # Calculate sentiment counts
                    counts = df["Sentiment"].value_counts().to_dict()

                    # Convert data to dictionary
                    results = df.to_dict(orient="records")

                    # CSV download data
                    csv_data = df.to_csv(index=False)

                    return render_template(
                        "dataset.html",
                        results=results,
                        columns=list(df.columns),
                        counts=counts,
                        download_data=csv_data
                    )

            except Exception as e:

                flash(f"Dataset analysis error: {e}")

    return render_template(
        "dataset.html",
        results=None,
        columns=None,
        counts=None,
        download_data=None
    )
@app.route("/analytics")
def analytics():
    hist=get_history()
    counts={}
    for row in hist: counts[row[2]]=counts.get(row[2],0)+1
    labels=list(counts.keys()); values=list(counts.values())
    return render_template("analytics.html", counts=counts, labels=labels, values=values, total=len(hist))

@app.route("/history")
def history():
    return render_template("history.html", history=get_history())

@app.route("/clear-history", methods=["POST"])
def clear_history():
    con=db(); con.execute("DELETE FROM history"); con.commit(); con.close()
    flash("Analysis history cleared.")
    return redirect(url_for("history"))

@app.route("/download-history")
def download_history():
    rows=get_history()
    df=pd.DataFrame(rows, columns=["ID","Text","Sentiment","Confidence","Created"])
    return send_file(io.BytesIO(df.to_csv(index=False).encode()), mimetype="text/csv",
                    as_attachment=True, download_name="sentiment_history.csv")

@app.route("/wordcloud")
def wordcloud():
    return render_template("wordcloud.html")

if __name__ == "__main__":
    db()
    app.run(debug=True)
