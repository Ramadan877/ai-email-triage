# AI Email Triage System

### A full-stack Machine Learning application built with FastAPI and Scikit-Learn that automatically classifies incoming emails into priority queues (High, Medium, Low).

Unlike static models, this application features a Continuous Learning Feedback Loop. If the AI makes a mistake, users can submit corrections through the web interface. The system stores this feedback in a SQLite database and can dynamically retrain its AI brain on-the-fly to become smarter over time.

# Features

### Smart Classification: 
Uses TF-IDF Vectorization and Logistic Regression (with custom hyperparameter tuning for rapid learning adaptation) to score email priority.

### Continuous Learning: 
Built-in SQLite database captures human feedback and actively boosts user corrections (500x weight) against the baseline dataset to force the AI to learn new rules.

### Plug-and-Play Auto-Setup: 
On its first run, the app automatically downloads the baseline dataset via Kaggle, cleans the data, trains the initial model, and saves its brain state. No manual setup required!

### Modern UI: 
A responsive, lightweight, single-page frontend built with pure HTML/JS/CSS, featuring toast notifications and dynamic state handling.

# Tech Stack

### Backend: FastAPI (Python)

### Machine Learning: Scikit-Learn, Pandas, NumPy, KaggleHub

### Database: SQLite

### Frontend: Vanilla HTML, CSS, JavaScript (Fetch API)

### Project Structure

├── app.py                  # The FastAPI web server and API endpoints
├── train_pipeline.py       # The ML pipeline (Data ingestion, cleaning, training)
├── requirements.txt        # Python dependencies
├── .gitignore              # Ignored files (models, databases, cache)
└── static/                 
    └── index.html          # The modern web interface


# Installation & Setup

## Because this project features an auto-setup script, getting it running on your local machine is incredibly easy.

### 1. Clone the repository

git clone [https://github.com/yourusername/ai-email-triage.git](https://github.com/yourusername/ai-email-triage.git)
cd ai-email-triage


### 2. Install dependencies
It is recommended to use a virtual environment.

pip install -r requirements.txt


### 3. Start the server

uvicorn app:app --reload


Note: On the very first run, the server will notice it doesn't have an AI brain (.pkl files). It will automatically download the Kaggle dataset, run the training pipeline, and create the .pkl and .db files before starting the web server. This takes about 5-10 seconds.

### 4. Open the App
Open your browser and navigate to http://127.0.0.1:8000.

How the Feedback Loop Works

Prediction: Paste an email into the UI. The FastAPI server runs the text through the TfidfVectorizer and LogisticRegression model to return a prediction.

Correction: If the prediction is wrong, the user selects the correct priority from the dropdown and clicks "Submit".

Storage: The correction is saved to training_corrections in email_database.db.

Retraining: When the Admin clicks "Retrain AI", the backend triggers train_pipeline.py. It pulls the original Kaggle dataset, injects the human corrections (multiplying them heavily to overcome the baseline statistical weight), generates a brand new model, and dynamically reloads it into FastAPI's RAM without dropping the server.

## Try it out !

Try pasting these examples into the UI to see how it reacts:

High Priority: "The server is broken and users can't login! I need help right now, we have a strict deadline today."

Medium Priority: "Quick question, how do I access the shared drive? Could that be discussed in our next meeting?"

Low Priority: "FYI - here is the weekly newsletter. No rush to read this, take as long as it takes."