
import numpy as np
from core.pca import PCA


class ImageReconstruction:
    def __init__(self, image_matrix, n_components):
        self.original = np.asarray(image_matrix, dtype=np.float64)

        if self.original.ndim != 2:
            raise ValueError("A imagem deve ser uma matriz 2D.")

        self.height, self.width = self.original.shape
        self.n_components = n_components

        self.pca = PCA(n_components=n_components)
        self.reduced = None
        self.reconstructed = None

    def compress(self):
        self.reduced = self.pca.fit_transform(self.original)
        return self.reduced

    def reconstruct(self):
        if self.reduced is None:
            raise RuntimeError("Execute compress() antes da reconstrução.")

        reconstructed = self.pca.inverse_transform(self.reduced)
        self.reconstructed = np.clip(reconstructed, 0, 255)

        return self.reconstructed

    def calculate_mse(self):
        if self.reconstructed is None:
            raise RuntimeError("Execute reconstruct() primeiro.")

        return float(np.mean(
            (self.original - self.reconstructed) ** 2
        ))

    def calculate_variance(self):
        if self.reduced is None:
            raise RuntimeError("Execute compress() primeiro.")

        return float(self.pca.explained_variance() * 100)

    def get_compression_info(self):
        if self.reduced is None or self.reconstructed is None:
            raise RuntimeError(
                "Execute compress() e reconstruct() primeiro."
            )

        original_values = self.height * self.width

        # PCA: matriz reduzida + componentes + média
        compressed_values = (
            self.height * self.n_components
            + self.width * self.n_components
            + self.width
        )

        reduction = (
            1 - compressed_values / original_values
        ) * 100

        return {
            "original_shape": self.original.shape,
            "reduced_shape": self.reduced.shape,
            "components": self.n_components,
            "original_values": original_values,
            "compressed_values": compressed_values,
            "reduction_percentage": reduction,
            "explained_variance": self.calculate_variance(),
            "mse": self.calculate_mse()
        }
