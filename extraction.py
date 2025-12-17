import numpy as np
import os
from descripteurs import concat_glcm_haralick_Bit

def extraction_Signature(chemin):
    L = []
    for root, _, files in os.walk(chemin):
        for file in files:
            if file.lower().endswith(('.jpg','.jpeg','.png','.bmp')):
                p = os.path.join(root, file)
                vect = concat_glcm_haralick_Bit(p)
                vect = np.array(vect, dtype=float)
                classe = os.path.basename(root)
                L.append([vect, classe, p])

    np.save("Signatures_Concat.npy", np.array(L, dtype=object))

extraction_Signature("DataSet")
