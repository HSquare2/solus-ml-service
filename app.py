from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# 定义请求体数据格式
class Review(BaseModel):
    text: str

# 初始化 FastAPI 应用
app = FastAPI(title="IMDB Sentiment Classifier")

# 加载训练好的模型（Pipeline: TF-IDF + LogisticRegression）
model = joblib.load("model.joblib")

@app.get("/")
def home():
    return {"message": "IMDB Sentiment Classifier API is running 🚀"}

@app.post("/predict")
def predict(review: Review):
    prediction = model.predict([review.text])[0]
    label = "positive" if prediction == 1 else "negative"
    return {"text": review.text, "prediction": label}

