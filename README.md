# Customer Feedback Intelligence Pipeline — Phase 1

NLP project for sentiment classification using customer review sentences.

## Project goal

The goal of this project is to build a simple end-to-end NLP pipeline that can classify short review sentences as positive or negative.

## Dataset

This project uses the **Sentiment Labelled Sentences** dataset from the **UCI Machine Learning Repository**. The dataset contains **3000 labelled sentences** collected from three sources:

- Amazon
- IMDb
- Yelp

Each sentence is labelled as:

- `1` = positive
- `0` = negative

Official source: [UCI Machine Learning Repository - Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)

## Files used

The project uses these dataset files:

- `amazon_cells_labelled.txt`
- `imdb_labelled.txt`
- `yelp_labelled.txt`

## Phase 1 pipeline

This first phase includes:

- loading and merging the raw text files
- basic text preprocessing
- TF-IDF feature extraction
- Logistic Regression model training
- evaluation with classification report
- confusion matrix
- feature importance analysis

## Tech stack

- Python
- pandas
- scikit-learn
- matplotlib
- joblib

## Project structure

```bash
Customer Feedback Intelligence Pipeline/
│
├── data/
│   ├── sentiment labelled sentences/
│   ├── sentiment_data.csv
│   └── sentiment_data_clean.csv
│
├── src/
│   ├── load_data.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── feature_importance.py
│  
│
├── models/
│   └── sentiment_model.joblib
│
├── requirements.txt
├── .gitignore
└── README.md