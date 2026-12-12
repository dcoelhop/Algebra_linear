
import streamlit as st
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Image Compression Lab",
    page_icon="🖼️",
    layout="wide"
)

st.title("Image Compression Lab")

st.subheader(
    "Compressão de imagens utilizando PCA"
)

st.sidebar.title("Menu")

pagina = st.sidebar.radio(
    "Selecione uma opção",
    [
        "Imagem Original",
        "Centralização dos Dados",
        "Matriz de Covariância",
        "Autovalores",
        "Autovetores",
        "Projeção PCA",
        "Reconstrução",
        "Compressão",
        "Análise de Resultados"
    ]
)

arquivo = st.sidebar.file_uploader(
    "Selecione uma imagem",
    type=["png", "jpg", "jpeg", "bmp"]
)

if arquivo is not None:

    imagem = Image.open(arquivo).convert("L")
    matriz = np.array(imagem)

    st.header(pagina)

    st.image(
        imagem,
        caption="Imagem original"
    )

    st.write("Dimensões:", matriz.shape)

    st.write("Matriz de pixels:")

    st.dataframe(matriz)

else:
    st.info("Carregue uma imagem para começar.")
