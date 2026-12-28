# Spam Message Detector

Web app that classifies a message as Spam / Not Spam.

**Tech:** Python, Flask, TF-IDF + Naive Bayes(written from scratch), SQLite, HTML, CSS

**Features:** register/login (hashed passwords), spam check with confidence, per-user history

## Run (Windows)
    python -m venv venv
    venv\Scripts\python -m pip install -r requirements.txt
    venv\Scripts\python app.py
Open http://127.0.0.1:5000

## Better accuracy
The included sample has only 30 messages, for demo use. Download the "SMS Spam Collection"
dataset from the UCI Machine Learning Repository, put the file `SMSSpamCollection`
(no extension) in the `data` folder, then run:

    venv\Scripts\python model.py

This prints accuracy, precision and recall. Restart the app to use the new data.

## Screenshots
<img width="542" height="606" alt="spam,not spam" src="https://github.com/user-attachments/assets/c77209ae-ef3b-497c-b717-da3de17aa44c" />

