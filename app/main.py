from fastapi import FastAPI

db = [
    {"id": 1, "name": "Item 1"},
    {"id": 2, "name": "Item 2"},    
]
app = FastAPI()
@app.get("/")
def root():
    return {"message": "Hello World"}

@app.get('/predict')
def predict():
    return {"message": "Predicting..."}# main.py     