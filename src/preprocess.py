import pandas as pd
import re

df=pd.read_csv('data/sentiment_data.csv')
def clean_text(text):
    text=text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
df['clean_sentence'] = df['sentence'].apply(clean_text)
print(df[['sentence', 'clean_sentence']].head())
df.to_csv('data/sentiment_data_clean.csv', index=False)