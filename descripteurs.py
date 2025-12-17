import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

def glcm_gray(chemin):
    img = cv2.imread(chemin, 0)
    img = cv2.resize(img, (128,128))
    glcm = graycomatrix(img, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    c1 = graycoprops(glcm, 'contrast')[0,0]
    c2 = graycoprops(glcm, 'homogeneity')[0,0]
    c3 = graycoprops(glcm, 'energy')[0,0]
    c4 = graycoprops(glcm, 'correlation')[0,0]
    return [float(c1), float(c2), float(c3), float(c4)]

def haralick_feat(chemin):
    img = cv2.imread(chemin, 0)
    img = cv2.resize(img, (64,64))
    m = float(np.mean(img))
    v = float(np.var(img))
    mn = float(np.min(img))
    mx = float(np.max(img))
    return [m, v, mn, mx]

def bit_feat(chemin):
    img = cv2.imread(chemin, 0)
    img = cv2.resize(img, (32,32))
    return list(map(float, img.flatten()))

def concat_glcm_haralick_Bit(chemin):
    return glcm_gray(chemin) + haralick_feat(chemin) + bit_feat(chemin)
