
import streamlit as st
import numpy as np
from PIL import Image
from io import BytesIO

from core.pca import PCA
from core.metrics import ImageMetrics


# CONFIGURACAO DA PAGINA

st.set_page_config(
    page_title="Image Compression Lab",
    page_icon="🖼️",
    layout="wide"
)

st.title("Image Compression Lab")

st.caption(
    "Compressão de imagens digitais utilizando "
    "autovalores, autovetores e PCA."
)


# FUNCOES AUXILIARES

@st.cache_data
def processar_imagem(conteudo):

    imagem = Image.open(
        BytesIO(conteudo)
    ).convert("L")

    matriz = np.array(imagem, dtype=np.float64)

    pca = PCA()
    pca.fit(matriz)

    return matriz, pca


def mostrar_matriz(matriz):

    matriz = np.atleast_2d(matriz)

    linhas, colunas = matriz.shape

    st.caption(
        f"Dimensão: {linhas} × {colunas}"
    )

    st.dataframe(
        np.round(matriz[:100, :100], 6)
    )

    if linhas > 100 or colunas > 100:
        st.caption(
            "Exibindo até 100 linhas e 100 colunas."
        )


# MENU LATERAL

st.sidebar.title("Image Compression Lab")

arquivo = st.sidebar.file_uploader(
    "Carregar imagem",
    type=["png", "jpg", "jpeg", "bmp"]
)

pagina = st.sidebar.radio(
    "Navegação",
    [
        "Imagem Original",
        "Centralização dos Dados",
        "Matriz de Covariância",
        "Autovalores",
        "Autovetores",
        "Projeção PCA",
        "Reconstrução"
    ]
)


# VALIDACAO

if arquivo is None:

    st.info("Carregue uma imagem para começar.")
    st.stop()


# PROCESSAMENTO PCA

try:

    with st.spinner("Processando imagem..."):

        matriz, pca = processar_imagem(
            arquivo.getvalue()
        )

except Exception as erro:

    st.error(f"Erro no processamento: {erro}")
    st.stop()


m, n = matriz.shape

media = pca.mean

centralizada = matriz - media

autovalores = pca.eigenvalues

autovetores = pca.eigenvectors


# SELECAO DE COMPONENTES

st.sidebar.divider()

st.sidebar.subheader("Componentes principais")

k = st.sidebar.number_input(
    "Número de componentes (k)",
    min_value=1,
    max_value=int(n),
    value=min(25, n),
    step=1
)

k = int(k)

variancia = float(
    np.sum(
        pca.explained_variance_ratio[:k]
    ) * 100
)

st.sidebar.metric(
    "Variância preservada",
    f"{variancia:.2f}%"
)

Vk = autovetores[:, :k]


# PAGINA 1 - IMAGEM ORIGINAL

if pagina == "Imagem Original":

    st.header("Imagem Original")

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            matriz.astype(np.uint8),
            caption="Imagem em escala de cinza"
        )

    with col2:

        st.metric("Altura", m)
        st.metric("Largura", n)
        st.metric("Quantidade de pixels", m * n)

    st.subheader("Matriz de pixels")

    mostrar_matriz(matriz)


# PAGINA 2 - CENTRALIZACAO

elif pagina == "Centralização dos Dados":

    st.header("Centralização dos Dados")

    st.write(
        "Calculamos a média de cada coluna "
        "e subtraímos dos dados originais."
    )

    st.latex(
        r"\mu_j=\frac{1}{m}"
        r"\sum_{i=1}^{m}x_{ij}"
    )

    st.subheader("Vetor de médias")

    mostrar_matriz(media)

    st.latex(r"X_c=X-\mu")

    st.subheader("Matriz centralizada")

    mostrar_matriz(centralizada)

    st.subheader("Médias após centralização")

    mostrar_matriz(
        np.mean(centralizada, axis=0)
    )


# PAGINA 3 - COVARIANCIA

elif pagina == "Matriz de Covariância":

    st.header("Matriz de Covariância")

    st.latex(
        r"C=\frac{X_c^TX_c}{m-1}"
    )

    covariancia = (
        centralizada.T @ centralizada
    ) / (m - 1)

    st.write(
        "A matriz de covariância representa "
        "a relação de variação entre as colunas."
    )

    mostrar_matriz(covariancia)


# PAGINA 4 - AUTOVALORES

elif pagina == "Autovalores":

    st.header("Autovalores")

    st.latex(
        r"\det(C-\lambda I)=0"
    )

    st.write(
        "Os autovalores representam a variância "
        "associada aos componentes principais."
    )

    st.dataframe(
        {
            "Componente": np.arange(
                1, len(autovalores) + 1
            ),
            "Autovalor": autovalores,
            "Variância (%)":
                pca.explained_variance_ratio * 100,
            "Variância acumulada (%)":
                pca.cumulative_variance()
        },
        hide_index=True
    )

    st.metric(
        "Maior autovalor",
        f"{autovalores[0]:.6f}"
    )

    st.metric(
        "Variância total",
        f"{np.sum(autovalores):.6f}"
    )


# PAGINA 5 - AUTOVETORES

elif pagina == "Autovetores":

    st.header("Autovetores")

    st.latex(r"Cv=\lambda v")

    st.write(
        "Os autovetores representam as "
        "direções principais de variação."
    )

    st.subheader("Matriz completa de autovetores")

    mostrar_matriz(autovetores)

    st.subheader("Autovetores selecionados")

    st.latex(
        r"V_k=[v_1,v_2,\ldots,v_k]"
    )

    mostrar_matriz(Vk)


# PAGINA 6 - PROJECAO PCA

elif pagina == "Projeção PCA":

    st.header("Projeção PCA")

    st.latex(r"Z=X_cV_k")

    projetada = centralizada @ Vk

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dimensão original",
        f"{m} × {n}"
    )

    col2.metric(
        "Dimensão reduzida",
        f"{m} × {k}"
    )

    col3.metric(
        "Variância preservada",
        f"{variancia:.2f}%"
    )

    st.subheader("Autovetores selecionados")

    mostrar_matriz(Vk)

    st.subheader("Matriz projetada")

    mostrar_matriz(projetada)


# PAGINA 7 - RECONSTRUCAO

elif pagina == "Reconstrução":

    st.header("Reconstrução da Imagem")

    st.latex(
        r"\hat{X}=ZV_k^T+\mu"
    )

    projetada = centralizada @ Vk

    reconstruida = (
        projetada @ Vk.T
    ) + media

    reconstruida = np.clip(
        np.rint(reconstruida),
        0,
        255
    ).astype(np.uint8)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Imagem original")

        st.image(
            matriz.astype(np.uint8)
        )

    with col2:

        st.subheader("Imagem reconstruída")

        st.image(reconstruida)

    # METRICAS

    metricas = ImageMetrics(
        matriz,
        reconstruida
    )

    valores_originais = m * n

    valores_reduzidos = (
        m * k + n * k + n
    )

    reducao = (
        1 - valores_reduzidos
        / valores_originais
    ) * 100

    st.subheader("Métricas de qualidade")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "MSE",
        f"{metricas.mse():.4f}"
    )

    c2.metric(
        "RMSE",
        f"{metricas.rmse():.4f}"
    )

    c3.metric(
        "PSNR",
        f"{metricas.psnr():.2f} dB"
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "Componentes",
        k
    )

    c5.metric(
        "Variância preservada",
        f"{variancia:.2f}%"
    )

    c6.metric(
        "Redução teórica",
        f"{reducao:.2f}%"
    )

    st.caption(
        "A redução teórica considera a quantidade "
        "de valores armazenados, não o tamanho "
        "real do arquivo em bytes."
    )

    st.subheader("Matriz reconstruída")

    mostrar_matriz(reconstruida)

    # DOWNLOAD DA IMAGEM

    buffer = BytesIO()

    Image.fromarray(reconstruida).save(
        buffer,
        format="PNG"
    )

    st.download_button(
        label="Baixar imagem reconstruída",
        data=buffer.getvalue(),
        file_name=f"reconstruida_k{k}.png",
        mime="image/png"
    )


# RODAPE

st.divider()

st.caption(
    "Image Compression Lab | "
    "Álgebra Linear aplicada à Computação"
)
