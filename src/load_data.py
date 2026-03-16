import pandas as pd
from pathlib import Path
data_path = Path('data\sentiment labelled sentences')
files = ['amazon_cells_labelled.txt', 'imdb_labelled.txt', 'yelp_labelled.txt']

def load_data():
    data = pd.DataFrame()
    for file in files:
        df = pd.read_csv(data_path/file, sep='\t', header=None)
        data = pd.concat([data, df], ignore_index=True)
    data.columns = ['sentence', 'label']
    return data

df=load_data()
print(df.head())
print(df.shape)
print(df.isnull().sum())
df.to_csv('data/sentiment_data.csv', index=False)