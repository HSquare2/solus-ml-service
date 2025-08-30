from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from datasets import concatenate_datasets
import joblib

print("📥 Loading dataset...")
dataset = load_dataset("imdb", split="train").shuffle(seed=42)

pos = dataset.filter(lambda x: x['label'] == 1).select(range(5000))
neg = dataset.filter(lambda x: x['label'] == 0).select(range(5000))
dataset_balanced = concatenate_datasets([pos, neg])

texts =list(dataset["text"])
labels = list(dataset["label"])

print("✂️ Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)

print("⚙️ Training model...")
# 管道：TF-IDF 向量化 + 逻辑回归分类器
clf = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=10000,      # 增加特征数量
        ngram_range=(1, 2),      # unigram + bigram
        stop_words='english'     # 去掉英文停用词
    )),
    ('lr', LogisticRegression(
        max_iter=2000,
        class_weight='balanced', # 自动平衡类别权重
        solver='liblinear'
    ))
])

clf.fit(X_train, y_train)

print("📊 Evaluating...")
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {acc:.4f}")

print("💾 Saving model...")
joblib.dump(clf, "model.joblib")
print("🎉 Model saved to model.joblib")


