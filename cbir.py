import numpy as np
import pickle
from distances import manhattan, euclidienne, chebychev, canberra
from descripteurs import concat_glcm_haralick_Bit

with open("meilleur_model.pkl", "rb") as f:
    model = pickle.load(f)

def recherche(image, dist, k):

    vect = np.array(concat_glcm_haralick_Bit(image), dtype=float)

    classe_pred = model.predict([vect])[0]

    data = np.load("Signatures_Concat.npy", allow_pickle=True)

    D = []

    for vec, classe, chemin in data:

        if classe != classe_pred:
            continue

        if dist == "manhattan":
            d = manhattan(vect, vec)
        elif dist == "euclidienne":
            d = euclidienne(vect, vec)
        elif dist == "chebychev":
            d = chebychev(vect, vec)
        else:
            d = canberra(vect, vec)

        D.append((d, classe, chemin))

    D.sort(key=lambda x: x[0])
    return D[:k]
