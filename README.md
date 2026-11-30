# Spam SMS & Email Classifier

An intelligent Machine Learning application that detects whether an SMS or email message is **Spam** or **Ham (Legitimate)** using Natural Language Processing (NLP) and Machine Learning.

## Project Overview

This project uses text preprocessing, TF-IDF feature extraction, and a Multinomial Naive Bayes classifier to identify unwanted or fraudulent messages.

The application provides an interactive web interface built with Streamlit, allowing users to enter messages and receive instant classification results.

## Features

- Spam and Ham message classification
- Natural Language Processing (NLP)
- TF-IDF text vectorization
- Multinomial Naive Bayes algorithm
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

| Component | Details |
|---|---|
| Algorithm | Multinomial Naive Bayes |
| Feature Extraction | TF-IDF Vectorization |
| Dataset | UCI SMS Spam Collection |
| Dataset Size | 5,572 messages |
| Training Samples | 4,456 |
| Testing Samples | 1,114 |
| Model Accuracy | 97.31% |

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
git clone https://github.com/noormalik360/spam-sms-email-classifier.git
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

For macOS/Linux:

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run src/app.py
```

Open the local URL displayed in your terminal to access the application.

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

The project uses the [UCI SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), containing 5,572 labelled SMS messages.

## Developer

**Noor Fatima**

BS Artificial Intelligence Student

Machine Learning Project

## License

Developed for educational and portfolio purposes.