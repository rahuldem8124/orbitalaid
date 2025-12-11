from ai import data_loader, model_trainer
from backend import api
from flask import Flask
import threading

def train():
    data = data_loader.load_data("satellite_data.csv")
    model_trainer.train_model(data)

if __name__ == "__main__":
    # Train model first
    train()

    # Start API server
    api.app.run(debug=True)
