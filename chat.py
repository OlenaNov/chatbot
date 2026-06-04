import random
import json
import torch
from model import NeuralNet, tokenize, bag_of_words

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with open('intents.json', 'r', encoding='utf-8') as json_data:
    intents = json.load(json_data)

FILE = "data.pth"
data = torch.load(FILE)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data["all_words"]
tags = data["tags"]
model_state = data["model_state"]

model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval() 

bot_name = "Gemini-Mini"
print("Chatbot pronto! Digita 'esci' per chiudere la chat.\n")

while True:
    sentence = input("Tu: ")
    if sentence.lower() == "esci":
        break

    sentence = tokenize(sentence)
    X = bag_of_words(sentence, all_words)
    X = X.reshape(1, X.shape[0]) 
    X = torch.from_numpy(X).to(device)

    outputs = model(X)
    _, predicted = torch.max(outputs, dim=1)

    tag = tags[predicted.item()]

    # Calcoliamo la probabilità con Softmax per evitare risposte a caso
    probs = torch.softmax(outputs, dim=1)
    prob = probs[0][predicted.item()]

    # Soglia di confidenza: se è inferiore al 75%, non siamo sicuri dell'intento
    if prob.item() > 0.75:
        for intent in intents['intents']:
            if tag == intent["tag"]:
                print(f"{bot_name}: {random.choice(intent['responses'])}")
    else:
        print(f"{bot_name}: Scusa, non ho capito la domanda... Puoi riformulare?")