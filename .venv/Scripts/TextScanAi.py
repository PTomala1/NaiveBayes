import numpy as np
import pandas as pd
import re as re
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
def getData(whatData):
    data = []
    try:
        with open(whatData + ".txt", encoding="utf-8") as f:
            for x in f:
                data.append(x.strip())
    except:
        print("An exception occurred while reading file")
    return data
run = True
texts = getData("texts")
labels = getData("labels")
vectorizer = CountVectorizer()
vocab = vectorizer.fit_transform(texts)
vocabTrain, vocabTest, labelTrain, labelTest = train_test_split(vocab, labels, test_size=0.33, random_state=42)
model = MultinomialNB()
model.fit(vocabTrain, labelTrain)
def train():
    global model, vocab
    vectorizer = CountVectorizer()
    vocab = vectorizer.fit_transform(texts)
    vocabTrain, vocabTest, labelTrain, labelTest = train_test_split(vocab, labels, test_size=0.33, random_state=42)
    model = MultinomialNB()
    model.fit(vocabTrain, labelTrain)
def accuricy():
    labelPredict = model.predict(vocabTest)
    print("Model accuricy: " + str(accuracy_score(labelTest, labelPredict)))
def predict_spam(text):
    vect_text = vectorizer.transform([text])
    proba = model.predict_proba(vect_text)[0]
    classification = 1 if proba[1] > proba[0] else 0
    print(("Wysłana wiadomość to prawdopodobnie spam" if classification == 1 else "Wysłana wiadomość prawdopodobnie nie jest spamem") + "\nPewność: " + str(proba[0] if proba[0] > proba[1] else proba[1]))
def loadTrainingData():
    global texts,labels
    texts = getData("texts")
    labels = getData("labels")
    print("Loaded training data succesfully")
def end():
    global run
    run = False
def help():
    return ""
def console(inputText):
    command, arg = "",""
    if re.search(":",inputText):
        command, arg = re.split(":",inputText)
    else:
        command = inputText
    if arg.startswith(" "):
        arg = arg.lstrip()
    match command.lower():
        case "predict": predict_spam(arg)
        case "train": train()
        case "loadtrainingdata": loadTrainingData()
        case "exit" : end()
        case "accuricy" : accuricy()
        case "info" : print("Model type: Multinomial Naive Bayes\nUse: Spam detection based on text content\nText processing method: Bag of Words (CountVectorizer)")
        case "help" : print("""Available commands:
- predict: <text>      -> Predict if text is spam or not
- train                -> Train the model
- loadtrainingdata     -> Load texts and labels from files
- accuricy             -> Show model accuracy
- info                 -> Show model details
- help                 -> Show this help message
- exit                 -> Exit the program""")
        case _ : print("type help for avaiable comments")
while run:
    consoleInput = input("_ ")
    console(consoleInput)