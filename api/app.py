from fastapi import FastAPI
from inference.predict import predict_toxicity

app = FastAPI()


@app.get("/")
def home():
    return {"message": "Toxic Detection API Running 🚀"}


@app.post("/predict")
def predict(text: str):

    result = predict_toxicity(text)

    return {"toxicity": result}