import numpy as np
import os
import pickle
from descripteurs import concat_glcm_haralick_Bit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


data = np.load("Signatures_Concat.npy", allow_pickle=True)

X = []
y = []

for vect, classe, chemin in data:
    X.append(np.array(vect, dtype=float))
    y.append(classe)

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=500, solver="lbfgs", multi_class="auto")


model.fit(X_train, y_train)

print("Score entraînement :", model.score(X_train, y_train))
print("Score test :", model.score(X_test, y_test))


with open("meilleur_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Modèle sauvegardé : meilleur_model.pkl")
