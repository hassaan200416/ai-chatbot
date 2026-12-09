# AI Customer Support Chatbot

A full-stack AI-powered customer support chatbot built as a semester project for the **Artificial Intelligence course at Bahria University (Spring 2026)**.

The system classifies user intent from natural language input using three ML models (Naive Bayes, K-nearest neighbors, and an artificial neural network) and returns context-appropriate responses in real time.

---

## Features

- Three ML models: Multinomial Naive Bayes, K-nearest neighbors (KNN), and Keras MLP (ANN)
- 27 customer support intent classes from the Bitext dataset
- Real-time intent classification with confidence scores
- Full NLP preprocessing pipeline (NLTK tokenisation, stopword removal, lemmatisation)
- TF-IDF feature extraction
- Persistent chat history via Supabase (PostgreSQL)
- Clean chat UI with model switcher, session stats, and intent badges
- Unit and API integration test suites

---

## Tech Stack

| Layer     | Technology                                     |
| --------- | ---------------------------------------------- |
| Language  | Python 3.11                                    |
| NLP       | NLTK                                           |
| Features  | Scikit-learn TF-IDF                            |
| ML Models | Scikit-learn Naive Bayes and KNN, Keras/TensorFlow ANN |
| Backend   | Flask, Flask-CORS                              |
| Database  | Supabase (PostgreSQL)                          |
| Frontend  | HTML5, CSS3, Vanilla JavaScript                |

---

## Project Structure

```text
ai-chatbot/
│
├── backend/
│ ├── app.py # Flask app + all routes
│ ├── config.py # Environment config
│ ├── preprocessor.py # NLP cleaning pipeline
│ ├── predictor.py # Model inference
│ ├── response_map.py # Intent → response text
│ ├── history.py # Supabase save/read
│ └── saved_models/ # Trained model files (gitignored)
│
├── ml/
│ ├── data/ # Dataset CSV (gitignored)
│ ├── train_nb.py # Train Naive Bayes
│ ├── train_knn.py # Train KNN
│ ├── train_ann.py # Train ANN
│ └── evaluate.py # Full evaluation report
│
├── frontend/
│ ├── index.html # Chat UI
│ ├── style.css # Styling
│ └── chat.js # Fetch API calls
│
├── tests/
│ ├── test_app.py # Route integration tests
│ └── test_preprocessor.py # Preprocessing unit tests
│
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/hassaan200416/ai-chatbot.git
cd ai-chatbot
```

### 2. Create virtual environment with Python 3.11

```bash
py -3.11 -m venv venv
venv\Scripts\Activate.ps1        # Windows
source venv/bin/activate          # Mac/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK data

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### 5. Configure environment variables

```bash
# Create a .env file in the repository root
```

Edit `.env` and fill in your Supabase URL and key:
FLASK_ENV=development
FLASK_SECRET_KEY=your-secret-key-here
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-anon-key-here
MODEL_TYPE=ann

### 6. Create the Supabase table

Run this SQL in your Supabase SQL Editor:

```sql
CREATE TABLE chat_history (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  session_id TEXT NOT NULL,
  user_message TEXT NOT NULL,
  bot_response TEXT NOT NULL,
  predicted_intent TEXT,
  confidence FLOAT,
  model_used TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_session_id ON chat_history(session_id);
ALTER TABLE chat_history ENABLE ROW LEVEL SECURITY;
-- Configure restricted backend access before using this table.
```

The session-based API and permissive CORS are intended for a classroom prototype, not public multi-user deployment without authentication and access-control hardening.

### 7. Download the dataset

Download the Bitext Customer Support Intent Dataset from:
https://www.kaggle.com/datasets/bitext/training-dataset-for-chatbotsvirtual-assistants

Place the CSV file at `ml/data/bitext_dataset.csv`.

### 8. Train the models

```bash
python ml/train_nb.py
python ml/train_knn.py
python ml/train_ann.py
```

### 9. Start the backend

```bash
cd backend
python app.py
```

### 10. Open the frontend

Open `frontend/index.html` in your browser.

---

## Model Evaluation

Run `python ml/evaluate.py` after training all three models to calculate accuracy, weighted precision, recall and F1 on the reconstructed held-out split. Confusion matrix images are included in `ml/`. Historical numerical results should be reproduced before being quoted as current results.

---

## API Endpoints

### `POST /api/chat`

```json
Request:  { "message": "I want to cancel my order", "session_id": "uuid" }
Response: { "response": "...", "intent": "cancel_order", "confidence": 0.99, "model_used": "ann" }
```

### `GET /api/history?session_id=<uuid>`

```json
Response: { "session_id": "uuid", "history": [ { "user_message": "...", "bot_response": "..." } ] }
```

### `GET /api/search`

Search past messages for a session. See [route implementation](backend/app.py) for parameters.

### `GET /api/health`

```json
Response: { "status": "ok", "model": "ann", "env": "development" }
```

---

## Running Tests

```bash
pytest tests/ -v
```

Test counts and pass status should be obtained from the current pytest run.

---

## Dataset

**Bitext Customer Support Intent Dataset**

- 21,534 utterances across 27 intent classes
- Split: 70% train / 15% validation / 15% test
- Source: https://www.kaggle.com/datasets/bitext/training-dataset-for-chatbotsvirtual-assistants

---

## Contributors

- Group Project — Bahria University, Spring 2026
- Course: Artificial Intelligence
