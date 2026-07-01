from fastapi import FastAPI
from pydantic import BaseModel
import os
import joblib # for loading the AI model (later replaced by pickle)
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import sqlite3
import pickle

from train_pipeline import run_pipeline

app = FastAPI(
    title="Email Triage AI",
    description="An AI that predicts the priority of emails.",
    version="1.0"
)

class EmailRequest(BaseModel):
    text:str

class FeedbackRequest(BaseModel):
    text: str
    predicted_priority: str
    correct_priority: str

# Check if the models exist
if not os.path.exists("email_model.pkl") or not os.path.exists("email_vectorizer.pkl"):
    print("First-time setup detected: Training AI models... (This would take a few seconds)")
    try:
        run_pipeline()
        print("Initial training complete !")
    except Exception as e:
        print(f"Initial training failed: {e}")
# load models
try:
    with open("email_model.pkl", "rb") as f:
        ai_model = pickle.load(f)
    with open("email_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
        print("AI Brain loaded successfully")
except Exception as e:
    ai_model = None
    vectorizer = None
    print(f"Warning: Model files not found. Reason: {e}")


@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/predict")
def predict_priority(email: EmailRequest):
    if ai_model is None:
        return {"error": "Model not trained."}

    cleaned_text = email.text.replace('Subject: ', '').lower()
    text_numeric = vectorizer.transform([cleaned_text])
    prediction = str(ai_model.predict(text_numeric)[0])

    return {
        "Input": email.text,
        "predicted_priority": prediction
    }


@app.post("/feedback")
def submit_feedback(feedback: FeedbackRequest):
    cx = sqlite3.connect("email_database.db")
    cursor = cx.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS training_corrections (
            text TEXT,
            predicted_priority TEXT,
            correct_priority TEXT
            )
    ''')

    cursor.execute(
        "INSERT INTO training_corrections (text, predicted_priority, correct_priority) VALUES (?, ?, ?)",
        (feedback.text, feedback.predicted_priority, feedback.correct_priority)
    )

    cx.commit()
    cx.close()

    return {"status": "Feedback saved! The AI will learn from this during the next training cycle."}

@app.post("/retrain")
def retrain_model():
    global ai_model, vectorizer # global tells python we want to update the brain variables for the whole server

    try:
        print("Starting retraining pipeline...")
        run_pipeline()

        with open("email_model.pkl", "rb") as f:
            ai_model = pickle.load(f)
        with open("email_vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        print("Retraining complete. New AI Brain loaded.")

        return {"status": "Success! The AI was retrained and is using its new brain!"}
    except Exception as e:
        print(f"Retraining failed: {e}")
        return {"error": str(e)}

