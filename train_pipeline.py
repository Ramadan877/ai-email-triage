import sqlite3
import joblib # for loading the AI model
import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
import pickle

"""
Pipeline:
    1- ingest email -> 
    2- normalize -> Normalization Layer 
    3- classify -> Classification Layer -> 'scikit-learn'
    4- score priority -> Prioritization Layer
    5- generate response -> Communication Layer
    6- store result -> Storage Layer
    7- expose via API -> Visualization Layer
"""

    
def receive_data():
    file_path = "spam_ham_dataset.csv"
    raw_df = kagglehub.dataset_load(
            KaggleDatasetAdapter.PANDAS,
            "venky73/spam-mails-dataset",
            file_path,
            pandas_kwargs={"compression": "zip", "index_col" : 0
            }
    )
    return raw_df


def transform_data(raw_df):
    cleaned_df = raw_df.copy()
    cleaned_df = cleaned_df.dropna() # drop missing values 
    cleaned_df = cleaned_df.drop_duplicates(subset=['text']) # drop duplicates
    cleaned_df['text'] = cleaned_df['text'].str.replace('Subject: ', '', regex=False).str.lower() # clean the text from redundant words 'subject'
    cleaned_df['text'] = cleaned_df['text'].str.lower()  # standardize the text to lowercase
    cleaned_df = cleaned_df[['text', 'label_num']] # keep only the columns we actually need
    return cleaned_df


def prioritize_data(cleaned_df):
    prioritized_df = cleaned_df.copy()

    conditions = [
        prioritized_df['text'].str.contains("urgent|broken|can't login|help|today|right now|deadline|must be done|please|till the evening|until next week", na=False),
        prioritized_df['text'].str.contains("question|how do i|information|bad news|could that be discussed|assign it to you|make it possible", na=False),
        prioritized_df['text'].str.contains("fyi|newsletter|not important|no rush|as long as it takes|not urgent|don't rush yourself", na=False)
    ]

    choices = ['high', 'medium', 'low']
    prioritized_df['priority'] = np.select(conditions, choices, default='not assigned')
    return prioritized_df

def merge_feedback_data(prioritized_df):
    print("\nChecking for human corrections in the database...")
    try: 
        cx = sqlite3.connect("email_database.db")
        feedback_df = pd.read_sql_query("SELECT text, correct_priority AS priority FROM training_corrections", cx)
        cx.close()

        if not feedback_df.empty:
            print(f"Found {len(feedback_df)} human corrections! Merging them...")
            # Boosting to * 500 to completely overwhelm the Kaggle training datasets' defaults with the user's judgement
            combined_df = pd.concat([prioritized_df, *( [feedback_df] * 500 )], ignore_index=True)
            return combined_df
        else:
            print("No human corrections found yet.")
            return prioritized_df
    except Exception as e:
        print(f"Feedback table doesn't exist yet. Skipping... (Reason: {e})")
        return prioritized_df

def classify_data(prioritized_df):
    print("\n Training the Multiclass AI Model (Logistic Regression)...")
    # Define our features and labels
    X = prioritized_df['text']
    y = prioritized_df['priority']

    # Vectorize
    vectorizer = TfidfVectorizer() # Term Frequency - Inverse Document Frequency
    X_numeric = vectorizer.fit_transform(X)

    # Train/Test Split: Keeping 0.2 -> 20% of the data for the test later
    X_train, X_test, y_train, y_test = train_test_split(
        X_numeric, y, test_size=0.2, random_state=42
    )

    #  # Initialize and train the Navie Bayes model (has been failing, so replaced with the Logistic Regression model)
    #  priority_model = MultinomialNB()
    #  priority_model.fit(X_train, y_train)


    # class_weight='balanced' forcing more care about rare categories, max_iter=1000 giving it enough time 
    priority_model = LogisticRegression(class_weight='balanced', max_iter=1000, C=100.0)

    priority_model.fit(X_train, y_train)

    test_predictions = priority_model.predict(X_test)
    print("\n--- AI PERFORMANCE REPORT ---")
    print(classification_report(y_test, test_predictions))

    # overwriting the old brain files with the new ones
    with open("email_model.pkl", "wb") as f:
        pickle.dump(priority_model, f)
    
    with open("email_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    classified_df = prioritized_df.copy()
    classified_df['ai_priority_prediction'] = priority_model.predict(X_numeric)
    return classified_df

def ingest_data(classified_df):

    cx = sqlite3.connect("email_database.db")
    print("\nSaving to database...")

    classified_df.to_sql(
        name="emails",
        con=cx,
        if_exists="replace",
        index=False
    )
    cx.close()

    print("Success! All emails safely stored in 'email_database.db'.")


def run_pipeline():
    raw_data = receive_data()
    cleaned_data = transform_data(raw_data)
    prioritized_data = prioritize_data(cleaned_data)
    smart_data = merge_feedback_data(prioritized_data)
    classified_data = classify_data(smart_data)
    ingest_data(classified_data)

if __name__ == "__main__":
    run_pipeline()

    
