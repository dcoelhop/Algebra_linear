
import streamlit as st
import numpy as np
from PIL import Image
from io import BytesIO, StringIO
from time import perf_counter
import csv

from core.pca import PCA
from core.metrics import ImageMetrics
from core.compression_web import PCACompressionWeb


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

pagina = st.sidebar.radio(
    "Navegação",
    [
        "Imagem Original",
        "Centralização dos Dados",
        "Matriz de Covariância",
        "Autovalores",
        "Autovetores",
        "Projeção PCA",
        "Reconstrução",
        "Compressão",
        "Descompressão",
        "Análise de Resultados"
    ]
)

# PAGINA DE DESCOMPRESSAO

if pagina == "Descompressão":
    st.header("Descompressão de Imagem")
    st.latex(r"\hat{X}=ZV_k^T+\mu")

    arquivo_npz = st.file_uploader(
        "Selecione o arquivo comprimido", type=["npz"],
        key="arquivo_comprimido"
    )
    if arquivo_npz is None:
        st.info("Carregue um arquivo NPZ para começar.")
        st.stop()

    try:
        dados = PCACompressionWeb.load(arquivo_npz.getvalue())
        max_k = int(dados["projected"].shape[1])
        m, n = map(int, dados["shape"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Dimensão original", f"{m} × {n}")
        c2.metric("Componentes armazenados", max_k)
        c3.metric("Tamanho do arquivo", PCACompressionWeb.format_size(arquivo_npz.size))

        import hashlib
        arquivo_id = hashlib.sha256(arquivo_npz.getvalue()).hexdigest()
        k_rec = int(st.number_input(
            "Componentes para reconstrução", min_value=1,
            max_value=max_k, value=max_k, step=1,
            key=f"k_descompressao_{arquivo_id}"
        ))
        reconstruida = PCACompressionWeb.reconstruct(dados, k_rec)
        st.subheader("Imagem reconstruída")
        st.image(reconstruida)

        if "eigenvalues" in dados and "total_variance" in dados:
            total = float(dados["total_variance"])
            if np.isfinite(total) and total > 0:
                variancia_rec = np.sum(dados["eigenvalues"][:k_rec]) / total * 100
                st.metric("Variância preservada", f"{variancia_rec:.2f}%")

        st.caption("MSE, RMSE e PSNR não estão disponíveis sem a imagem original de referência.")
        with st.expander("Matriz projetada"):
            mostrar_matriz(dados["projected"][:, :k_rec])
        with st.expander("Matriz de autovetores"):
            mostrar_matriz(dados["eigenvectors"][:, :k_rec])
        with st.expander("Vetor de médias"):
            mostrar_matriz(dados["mean"])

        buffer = BytesIO()
        Image.fromarray(reconstruida).save(buffer, format="PNG")
        st.download_button(
            "Baixar imagem reconstruída", data=buffer.getvalue(),
            file_name=f"reconstruida_k{k_rec}.png", mime="image/png"
        )
    except Exception as erro:
        st.error(f"Erro na descompressão: {erro}")

    st.stop()


arquivo = st.sidebar.file_uploader(
    "Carregar imagem",
    type=["png", "jpg", "jpeg", "bmp"]
)

# VALIDACAO

if arquivo is None:

    st.info("Carregue uma imagem para começar. O seletor de componentes aparecerá aqui após o processamento.")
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

# O controle fica na área principal e mantém o valor entre páginas.
import hashlib
imagem_id = hashlib.sha256(arquivo.getvalue()).hexdigest()
if st.session_state.get("pca_imagem_id") != imagem_id:
    st.session_state["pca_imagem_id"] = imagem_id
    st.session_state["componentes_pca"] = min(25, int(n))

st.subheader("Componentes principais")
k = int(st.number_input(
    "Número de componentes (k)",
    min_value=1,
    max_value=int(n),
    step=1,
    key="componentes_pca"
))
st.caption(f"Selecione de 1 a {n} componentes.")
variancia = float(np.sum(pca.explained_variance_ratio[:k]) * 100)
st.metric("Variância preservada", f"{variancia:.2f}%")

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


# PAGINA 8 - COMPRESSAO

elif pagina == "Compressão":

    st.header("Compressão de Imagem")

    st.latex(r"Z=X_cV_k")

    st.write(
        "A compressão armazena somente os "
        "componentes principais selecionados "
        "e as informações necessárias "
        "para reconstruir a imagem."
    )

    st.image(
        matriz.astype(np.uint8),
        caption="Imagem original",
        width=400
    )

    # GERAR ARQUIVO COMPRIMIDO

    conteudo_npz = PCACompressionWeb.compress(
        matriz,
        pca,
        k
    )

    tamanho_original = arquivo.size

    tamanho_bruto = m * n

    tamanho_comprimido = len(conteudo_npz)

    reducao_real = (
        1 - tamanho_comprimido
        / tamanho_original
    ) * 100

    reducao_bruta = (
        1 - tamanho_comprimido
        / tamanho_bruto
    ) * 100

    taxa = (
        tamanho_original
        / tamanho_comprimido
    )

    # METRICAS

    st.subheader("Resultados da compressão")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Arquivo original",
        PCACompressionWeb.format_size(
            tamanho_original
        )
    )

    c2.metric(
        "Arquivo comprimido",
        PCACompressionWeb.format_size(
            tamanho_comprimido
        )
    )

    c3.metric(
        "Redução real",
        f"{reducao_real:.2f}%"
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "Componentes utilizados",
        k
    )

    c5.metric(
        "Variância preservada",
        f"{variancia:.2f}%"
    )

    c6.metric(
        "Taxa de compressão",
        f"{taxa:.2f}:1"
    )

    st.metric(
        "Redução em relação aos pixels brutos",
        f"{reducao_bruta:.2f}%"
    )

    if tamanho_comprimido < tamanho_original:

        st.success(
            "O arquivo comprimido é menor "
            "que o arquivo original."
        )

    else:

        st.warning(
            "O arquivo comprimido não é menor "
            "que o original. Experimente reduzir "
            "o número de componentes."
        )

    # INFORMACOES ARMAZENADAS

    st.subheader("Matrizes armazenadas")

    st.dataframe(
        {
            "Informação": [
                "Matriz projetada",
                "Autovetores",
                "Vetor de médias"
            ],

            "Dimensão": [
                f"{m} × {k}",
                f"{n} × {k}",
                f"1 × {n}"
            ],

            "Quantidade de valores": [
                m * k,
                n * k,
                n
            ]
        },

        hide_index=True
    )

    # DOWNLOAD DO ARQUIVO COMPRIMIDO

    st.download_button(
        label="Baixar arquivo comprimido",
        data=conteudo_npz,
        file_name=f"imagem_comprimida_k{k}.npz",
        mime="application/octet-stream"
    )


# PAGINA 10 - ANALISE DE RESULTADOS

elif pagina == "Análise de Resultados":
    st.header("Análise Comparativa de Resultados")
    st.write("Compare a qualidade e o tamanho real do NPZ para diferentes valores de k.")
    sugestoes = sorted({min(n, x) for x in [1, 5, 10, 25, 50, 100, k]})
    entrada = st.text_input("Componentes a testar (separados por vírgula)",
                            value=", ".join(map(str, sugestoes)))
    if st.button("Executar análise", type="primary"):
        try:
            ks = sorted({int(x.strip()) for x in entrada.split(",")})
            if not ks or len(ks) > 20 or any(x < 1 or x > n for x in ks):
                raise ValueError(f"Informe até 20 valores distintos entre 1 e {n}.")
            resultados = []
            progresso = st.progress(0)
            for i, ki in enumerate(ks):
                inicio = perf_counter()
                npz = PCACompressionWeb.compress(matriz, pca, ki)
                tempo_c = perf_counter() - inicio
                inicio = perf_counter()
                dados = PCACompressionWeb.load(npz)
                rec = PCACompressionWeb.reconstruct(dados, ki)
                tempo_r = perf_counter() - inicio
                met = ImageMetrics(matriz, rec)
                resultados.append({
                    "k": ki,
                    "Variância (%)": float(np.sum(pca.explained_variance_ratio[:ki])*100),
                    "MSE": met.mse(), "RMSE": met.rmse(), "PSNR (dB)": met.psnr(),
                    "Redução teórica (%)": 100*(1-(m*ki+n*ki+n)/(m*n)),
                    "NPZ (bytes)": len(npz),
                    "Redução real (%)": 100*(1-len(npz)/arquivo.size),
                    "Redução vs. bruto (%)": 100*(1-len(npz)/(m*n)),
                    "Compressão (s)": tempo_c, "Descompressão (s)": tempo_r,
                })
                progresso.progress((i+1)/len(ks))
            st.session_state["analise_pca"] = (arquivo.getvalue(), resultados)
        except Exception as erro:
            st.session_state.pop("analise_pca", None)
            st.error(f"Erro na análise: {erro}")
    salvo = st.session_state.get("analise_pca")
    if salvo and salvo[0] == arquivo.getvalue():
        resultados = salvo[1]
        st.dataframe(resultados, hide_index=True)
        candidatos = [r for r in resultados if r["Variância (%)"] >= 95 and r["Redução real (%)"] > 0]
        if candidatos:
            melhor = min(candidatos, key=lambda r: r["NPZ (bytes)"])
            st.success(f"Entre os valores testados, k={melhor['k']} gera o menor NPZ com pelo menos 95% de variância e redução real positiva.")
        else:
            st.info("Nenhum valor testado atingiu simultaneamente 95% de variância e redução real positiva.")
        st.caption("Métricas calculadas sobre a imagem em cinza reconstruída do NPZ. Redução real compara o NPZ com o arquivo enviado; redução teórica compara quantidades de valores. Tempos excluem o ajuste inicial do PCA e variam conforme o servidor.")
        saida = StringIO()
        writer = csv.DictWriter(saida, fieldnames=list(resultados[0]), delimiter=';')
        writer.writeheader()
        writer.writerows(resultados)
        st.download_button("Baixar resultados CSV", saida.getvalue().encode('utf-8-sig'),
                           file_name="resultados_pca.csv", mime="text/csv")


# RODAPE

st.divider()

st.caption(
    "Image Compression Lab | "
    "Álgebra Linear aplicada à Computação"
)
