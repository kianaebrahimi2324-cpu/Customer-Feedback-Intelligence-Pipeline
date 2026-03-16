import joblib
import pandas as pd

model = joblib.load("models/sentiment_model.joblib")

tfidf = model.named_steps["tfidf"]
clf = model.named_steps["clf"]

feature_names = tfidf.get_feature_names_out()
coefficients = clf.coef_[0]

importance_df = pd.DataFrame({
    "word": feature_names,
    "coefficient": coefficients
})

top_positive = importance_df.sort_values(by="coefficient", ascending=False).head(20)
top_negative = importance_df.sort_values(by="coefficient", ascending=True).head(20)

print("\nTop positive words:\n")
print(top_positive)

print("\nTop negative words:\n")
print(top_negative)
