
# Spam SMS & Email Classifier

An intelligent Machine Learning application that detects whether an SMS or email message is Spam or Ham (Legitimate).

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning techniques to classify text messages into two categories:

- Spam: Unwanted or potentially fraudulent messages.
- Ham: Legitimate messages.

The application provides an interactive web interface developed using Streamlit.

## Features

- Text message classification
- Spam and Ham detection
- TF-IDF text vectorization
- Multinomial Naive Bayes classifier
- Prediction confidence score
- Interactive Streamlit web application
- Color-coded prediction results
- User-friendly interface

## Technologies Used

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Machine Learning Model

**Algorithm:** Multinomial Naive Bayes

**Feature Extraction:** TF-IDF Vectorization

**Dataset:** UCI SMS Spam Collection

**Dataset Size:** 5,572 messages

**Training Samples:** 4,456

**Testing Samples:** 1,114

**Model Accuracy:** 97.31%

## Project Structure

```text
spam-sms-email-classifier/
│
├── dataset/
│   ├── SMSSpamCollection.tsv
│   └── processed_sms.csv
│
├── models/
│   ├── spam_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── src/
│   ├── explore_data.py
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   └── app.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation & Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to Project Directory

```bash
cd spam-sms-email-classifier
```

### 3. Create Virtual Environment

```bash
python3 -m venv venv
```

### 4. Activate Virtual Environment

For macOS:

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Web Application

```bash
streamlit run src/app.py
```

Open the local URL displayed in your terminal.

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 97.31% |
| Ham Precision | 0.97 |
| Ham Recall | 1.00 |
| Spam Precision | 1.00 |
| Spam Recall | 0.80 |
| Spam F1-Score | 0.89 |

## Dataset

The project uses the SMS Spam Collection Dataset from the UCI Machine Learning Repository.

## Developer

**Noor Fatima**

BS Artificial Intelligence Student

Founder & Developer

## License

This project is developed for educational and portfolio purposes.
