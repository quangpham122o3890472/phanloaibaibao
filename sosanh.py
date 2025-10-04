import pandas as pd
import ast
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# 1. Đọc file Excel
df = pd.read_excel("arxiv_data.xlsx")

# 2. Chuẩn hóa nhãn
def extract_main_category(term_list_str):
    try:
        terms = ast.literal_eval(term_list_str)
        if len(terms) == 0:
            return None
        main = terms[0].split('.')[0]
        valid = {"cs","math","stat","eess","physics","q-bio","q-fin","cond-mat","astro-ph","quant-ph","nlin","econ"}
        return main if main in valid else None
    except:
        return None

df["label"] = df["terms"].apply(extract_main_category)
df = df.dropna(subset=["label"])
df["text"] = df["titles"] + " " + df["summaries"]
df = df.dropna(subset=["text"])

# 3. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 4. Định nghĩa các mô hình
models = {
    "Logistic Regression": LogisticRegression(max_iter=200, n_jobs=-1),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(),
    "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
}

results = {}

# 5. Huấn luyện và đánh giá
for name, clf in models.items():
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1,2))),
        ("clf", clf)
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n=== {name} ===")
    print("Accuracy:", acc)
    print(classification_report(y_test, y_pred))

# 6. Vẽ sơ đồ so sánh Accuracy
plt.bar(results.keys(), results.values())
plt.ylabel("Accuracy")
plt.title("So sánh hiệu suất các mô hình")
plt.xticks(rotation=20)
plt.show()
