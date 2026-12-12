
import numpy as np


class ImageMetrics:

    def __init__(self, original, reconstructed):
        self.original = np.asarray(original, dtype=np.float64)
        self.reconstructed = np.asarray(
            reconstructed, dtype=np.float64
        )

        if self.original.shape != self.reconstructed.shape:
            raise ValueError(
                "As imagens precisam ter as mesmas dimensões."
            )

        if not np.all(np.isfinite(self.original)):
            raise ValueError("Imagem original contém valores inválidos.")

        if not np.all(np.isfinite(self.reconstructed)):
            raise ValueError("Imagem reconstruída contém valores inválidos.")

    def mse(self):
        """Erro médio quadrático."""

        return float(np.mean(
            (self.original - self.reconstructed) ** 2
        ))

    def rmse(self):
        """Raiz do erro médio quadrático."""

        return float(np.sqrt(self.mse()))

    def psnr(self, max_pixel=255):
        """Relação sinal-ruído de pico, em decibéis."""

        error = self.mse()

        if error == 0:
            return float("inf")

        return float(
            10 * np.log10((max_pixel ** 2) / error)
        )

    def compression_reduction(self, original_values,
                              compressed_values):
        """Redução teórica na quantidade de valores."""

        if original_values <= 0 or compressed_values < 0:
            raise ValueError("Quantidade de valores inválida.")

        return float(
            (1 - compressed_values / original_values) * 100
        )

    def calculate_all(self):
        """Retorna as métricas de qualidade."""

        return {
            "MSE": self.mse(),
            "RMSE": self.rmse(),
            "PSNR": self.psnr(),
        }
