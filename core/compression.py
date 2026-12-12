
import os
import numpy as np


class PCACompression:

    @staticmethod
    def compress(matrix, pca, k, path):

        matrix = np.asarray(matrix, dtype=np.float64)

        height, width = matrix.shape

        if not 1 <= k <= pca.eigenvectors.shape[1]:
            raise ValueError(
                "Quantidade de componentes inválida."
            )

        # Seleciona os autovetores
        vectors = pca.eigenvectors[:, :k]

        # Vetor de médias
        mean = pca.mean

        # Centralização
        centered = matrix - mean

        # Projeção PCA
        projected = centered @ vectors

        # Garante a extensão correta
        if not str(path).lower().endswith(".npz"):
            path = str(path) + ".npz"

        # Armazena a representação comprimida
        np.savez_compressed(
            path,
            projected=projected.astype(np.float32),
            vectors=vectors.astype(np.float32),
            mean=np.asarray(mean, dtype=np.float32),
            shape=np.array([height, width]),
            components=np.array(k)
        )

        # Tamanho da imagem bruta em uint8
        original_size = height * width

        # Tamanho real do arquivo comprimido
        compressed_size = os.path.getsize(path)

        reduction = (
            1 - compressed_size / original_size
        ) * 100

        ratio = original_size / compressed_size

        return {
            "path": path,
            "components": k,
            "original_size": original_size,
            "compressed_size": compressed_size,
            "reduction": reduction,
            "ratio": ratio
        }

    @staticmethod
    def decompress(path):

        with np.load(
            path,
            allow_pickle=False
        ) as data:

            projected = data["projected"]
            vectors = data["vectors"]
            mean = data["mean"]
            shape = tuple(data["shape"])
            k = int(data["components"].item())

        # Validação das dimensões
        if (
            len(shape) != 2
            or projected.shape != (shape[0], k)
            or vectors.shape != (shape[1], k)
            or mean.size != shape[1]
        ):
            raise ValueError(
                "Arquivo PCA inválido."
            )

        mean = mean.reshape(1, shape[1])

        # Reconstrução matricial
        reconstructed = (
            projected @ vectors.T + mean
        )

        # Conversão para pixels
        reconstructed = np.rint(
            np.clip(reconstructed, 0, 255)
        ).astype(np.uint8)

        return reconstructed

    @staticmethod
    def format_size(size):

        size = float(size)

        for unit in ["B", "KB", "MB", "GB"]:

            if size < 1024 or unit == "GB":
                return f"{size:.2f} {unit}"

            size /= 1024
