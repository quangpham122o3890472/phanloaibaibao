import pandas as pd
import ast
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, 
    accuracy_score, 
    confusion_matrix, 
    ConfusionMatrixDisplay
)
import joblib
import matplotlib.pyplot as plt

# 1. Đọc file Excel
df = pd.read_excel(r"C:\Users\TUF\Downloads\phanloaibao\arxiv_data.xlsx")

# 2. Hàm chuẩn hóa nhãn chính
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

# 3. Chuẩn hóa dữ liệu
df["label"] = df["terms"].apply(extract_main_category)
df = df.dropna(subset=["label"])
df["text"] = df["titles"] + " " + df["summaries"]
df = df.dropna(subset=["text"])

# 4. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 5. Pipeline: TF-IDF + LogisticRegression
model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1,2))),
    ("clf", LogisticRegression(max_iter=200, n_jobs=-1))
])

model.fit(X_train, y_train)

# 6. Đánh giá mô hình
y_pred = model.predict(X_test)

print("📊 Accuracy:", accuracy_score(y_test, y_pred))
print("\n🔎 Classification Report:\n", classification_report(y_test, y_pred))

# 7. Confusion Matrix trực quan
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot(xticks_rotation=45, cmap="Blues")
plt.title("Confusion Matrix - Arxiv Classifier")
plt.show()

# 8. Lưu mô hình
joblib.dump(model, "arxiv_classifier.pkl")
print("✅ Đã lưu mô hình vào arxiv_classifier.pkl")

# 9. Hàm dự đoán văn bản mới
def predict_category(text):
    model = joblib.load("arxiv_classifier.pkl")
    return model.predict([text])[0]

# Ví dụ test
sample = "We propose a novel method for learning image representations using attention-based networks."
print("➡️ Dự đoán:", predict_category(sample))
