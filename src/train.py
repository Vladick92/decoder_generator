from training_utils import train_decoder
from classes_for_decoder import model
import torch

# Training model, model is already defined in classes_for_decoder.py
train_decoder(model)

# Saving only parameters of model
torch.save(model.state_dict(),'./model_weights.pth')