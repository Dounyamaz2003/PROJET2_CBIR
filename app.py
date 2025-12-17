import streamlit as st
from cbir import recherche
from PIL import Image
import numpy as np
import tempfile
import os

st.title("CBIR – Projet IA2")

dist = st.selectbox("Distance :", ["manhattan","euclidienne","chebychev","canberra"])
K = st.slider("Top K :", 1, 20, 5)

u = st.file_uploader("Image requête", type=["jpg","png","jpeg"])

if u:
    img = Image.open(u)
    st.image(img)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        img.save(tmp.name)
        tmp_path = tmp.name

    R = recherche(tmp_path, dist, K)

    st.subheader("Résultats :")

    for d, classe, chemin in R:
        st.image(chemin, width=200, caption=f"{classe} — {d:.2f}")
