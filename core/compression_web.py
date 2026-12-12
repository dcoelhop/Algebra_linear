
import numpy as np

from io import BytesIO
from zipfile import ZipFile


class PCACompressionWeb:

    @staticmethod
    def compress(matrix, pca, k):

        matrix = np.asarray(
            matrix,
            dtype=np.float64
        )

        m, n = matrix.shape

        if not 1 <= k <= n:
            raise ValueError(
                "Número de componentes inválido."
            )

        # Selecionar autovetores

        eigenvectors = pca.eigenvectors[:, :k]

        # Centralizar os dados

        centered = matrix - pca.mean

        # Projetar os dados

        projected = centered @ eigenvectors

        # Criar arquivo em memória

        buffer = BytesIO()

        np.savez_compressed(
            buffer,

            projected=projected.astype(
                np.float32
            ),

            eigenvectors=eigenvectors.astype(
                np.float32
            ),

            mean=pca.mean.astype(
                np.float32
            ),

            shape=np.array(
                [m, n],
                dtype=np.int64
            ),

            components=np.array(k),

            eigenvalues=pca.eigenvalues[:k],

            total_variance=np.sum(
                pca.eigenvalues
            )
        )

        return buffer.getvalue()


    @staticmethod
    def load(content):

        # Limitar arquivos descompactados

        with ZipFile(BytesIO(content)) as zip_file:

            total_size = sum(
                item.file_size
                for item in zip_file.infolist()
            )

            if total_size > 128 * 1024 * 1024:

                raise ValueError(
                    "Arquivo excede o limite permitido."
                )

        # Carregar matrizes

        with np.load(
            BytesIO(content),
            allow_pickle=False
        ) as data:

            required = {
                "projected",
                "mean",
                "shape",
                "components"
            }

            if not required.issubset(data.files):

                raise ValueError(
                    "Arquivo NPZ inválido."
                )

            result = {
                name: data[name]
                for name in required
            }

            if "eigenvectors" in data.files:
                result["eigenvectors"] = data["eigenvectors"]
            elif "vectors" in data.files:
                result["eigenvectors"] = data["vectors"]
            else:
                raise ValueError("Autovetores não encontrados.")

            for name in [
                "eigenvalues",
                "total_variance"
            ]:

                if name in data.files:
                    result[name] = data[name]

        Z = result["projected"]
        V = result["eigenvectors"]
        mean = result["mean"]
        if mean.ndim == 2 and mean.shape[0] == 1:
            mean = result["mean"] = mean.reshape(-1)

        if result["shape"].shape != (2,):
            raise ValueError("Dimensões inválidas.")

        m, n = map(int, result["shape"])

        k = int(result["components"])

        if (
            m < 2
            or n < 1
            or not 1 <= k <= n
            or m * n > 16_000_000
            or Z.shape != (m, k)
            or V.shape != (n, k)
            or mean.shape != (n,)
        ):

            raise ValueError(
                "Dimensões incompatíveis."
            )

        for matrix in [Z, V, mean]:

            if not np.issubdtype(
                matrix.dtype,
                np.floating
            ):

                raise ValueError(
                    "Tipo de matriz inválido."
                )

            if not np.all(np.isfinite(matrix)):

                raise ValueError(
                    "O arquivo contém valores inválidos."
                )

        return result


    @staticmethod
    def reconstruct(data, k=None):

        Z = data["projected"]

        V = data["eigenvectors"]

        mean = data["mean"]

        max_components = Z.shape[1]

        if k is None:
            k = max_components

        if not 1 <= k <= max_components:

            raise ValueError(
                "Número de componentes indisponível."
            )

        # Selecionar componentes armazenados

        Zk = Z[:, :k].astype(np.float64)

        Vk = V[:, :k].astype(np.float64)

        # Reconstrução da imagem

        reconstructed = (
            Zk @ Vk.T
        ) + mean

        reconstructed = np.clip(
            np.rint(reconstructed),
            0,
            255
        )

        return reconstructed.astype(np.uint8)


    @staticmethod
    def format_size(size):

        size = float(size)

        for unit in ["B", "KB", "MB", "GB"]:

            if size < 1024 or unit == "GB":

                return f"{size:.2f} {unit}"

            size /= 1024
