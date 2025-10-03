from fastapi import FastAPI
import torch
from XOR.simpleXOR import run_trained_model_XOR
from exp1.logic_manual import run_basic_logic
from exp1.logic_torch import run_torch_manual
from exp1.logic_train import run_trained_model
from fastapi.middleware.cors import CORSMiddleware
from skill.ANDnet import training_model
from pydantic import BaseModel

app = FastAPI()
model = training_model()

# Input model for /test-and
class Input(BaseModel):
    x1: float
    x2: float

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Updated GET routes to match frontend structure
@app.get("/manual")
def manual():
    return {
        "title": "Manual Python Implementation",
        "results": run_basic_logic()
    }

@app.get("/torch-threshold")
def torch_threshold():
    return {
        "title": "PyTorch Threshold",
        "results": run_torch_manual()
    }

@app.get("/torch-trained")
def torch_trained():
    return {
        "title": "Trained Model (Gradient Descent)",
        "results": run_trained_model()
    }

@app.get("/xor-train-results")
def xor_train_results():
    return {
        "title": "XOR Train Results",
        "results": run_trained_model_XOR()
    }

# POST route for AND prediction
@app.post("/test-and")
def test_and(data: Input):
    input_tensor = torch.tensor([[data.x1, data.x2]], dtype=torch.float32)
    with torch.no_grad():
        out = model(input_tensor)
        pred = round(float(out[0][0]))
    return {"pred": pred}
