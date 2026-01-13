from training_utils import *
from classes_for_decoder import *
from constants import *

# Loading model
model=TransformerDecoderGenerator(VOCAB_SIZE).to(DEV)
model.load_state_dict(torch.load('./model_weights.pth',map_location=DEV))

# Generating sequence of words using previously loaded model
print(generate('hello',max_len_tokens=10))