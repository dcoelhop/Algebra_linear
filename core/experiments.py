
import numpy as np
import matplotlib.pyplot as plt

from core.reconstruction import ImageReconstruction
from core.metrics import ImageMetrics


class PCAExperiments:

    def __init__(self, image_matrix):
        self.image = np.asarray(image_matrix, dtype=np.float64)
        self.results = []

    def run(self, components_list):

        self.results = []

        for k in components_list:

            if not isinstance(k, (int, np.integer)):
                raise ValueError("Os valores de k devem ser inteiros.")

            if not 1 <= k <= self.image.shape[1]:
                raise ValueError(
                    f"k={k} inválido para uma imagem com "
                    f"{self.image.shape[1]} colunas."
                )

            model = ImageReconstruction(self.image, k)

            model.compress()
            reconstructed = model.reconstruct()

            metrics = ImageMetrics(
                self.image,
                reconstructed
            )

            info = model.get_compression_info()

            result = {
                "k": k,
                "variance": info["explained_variance"],
                "mse": metrics.mse(),
                "rmse": metrics.rmse(),
                "psnr": metrics.psnr(),
                "reduction": info["reduction_percentage"],
                "reconstructed": reconstructed
            }

            self.results.append(result)

            print(f"\nComponentes: {k}")
            print(f"Variância preservada: {result['variance']:.2f}%")
            print(f"MSE: {result['mse']:.4f}")
            print(f"RMSE: {result['rmse']:.4f}")
            print(f"PSNR: {result['psnr']:.2f} dB")
            print(f"Redução teórica: {result['reduction']:.2f}%")

        return self.results

    def plot_results(self):

        if not self.results:
            raise RuntimeError("Execute run() antes de gerar os gráficos.")

        k = [r["k"] for r in self.results]
        variance = [r["variance"] for r in self.results]
        mse = [r["mse"] for r in self.results]
        psnr = [r["psnr"] for r in self.results]
        reduction = [r["reduction"] for r in self.results]

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        axes[0, 0].plot(k, variance, marker="o")
        axes[0, 0].set_title("Variância preservada")
        axes[0, 0].set_xlabel("Componentes principais (k)")
        axes[0, 0].set_ylabel("Variância (%)")
        axes[0, 0].grid(True)

        axes[0, 1].plot(k, mse, marker="o")
        axes[0, 1].set_title("Erro quadrático médio")
        axes[0, 1].set_xlabel("Componentes principais (k)")
        axes[0, 1].set_ylabel("MSE")
        axes[0, 1].grid(True)

        axes[1, 0].plot(k, psnr, marker="o")
        axes[1, 0].set_title("Qualidade da reconstrução")
        axes[1, 0].set_xlabel("Componentes principais (k)")
        axes[1, 0].set_ylabel("PSNR (dB)")
        axes[1, 0].grid(True)

        axes[1, 1].plot(k, reduction, marker="o")
        axes[1, 1].set_title("Redução teórica de valores")
        axes[1, 1].set_xlabel("Componentes principais (k)")
        axes[1, 1].set_ylabel("Redução (%)")
        axes[1, 1].axhline(0, linestyle="--")
        axes[1, 1].grid(True)

        plt.tight_layout()
        plt.show()

    def compare_images(self):

        if not self.results:
            raise RuntimeError("Execute run() antes da comparação.")

        total = len(self.results) + 1

        fig, axes = plt.subplots(
            1, total,
            figsize=(4 * total, 4)
        )

        axes[0].imshow(self.image, cmap="gray", vmin=0, vmax=255)
        axes[0].set_title("Original")
        axes[0].axis("off")

        for i, result in enumerate(self.results, start=1):

            axes[i].imshow(
                result["reconstructed"],
                cmap="gray",
                vmin=0,
                vmax=255
            )

            axes[i].set_title(
                f"k = {result['k']}\n"
                f"Variância: {result['variance']:.1f}%"
            )

            axes[i].axis("off")

        plt.tight_layout()
        plt.show()


    def run_for_variance(self, targets):

        from core.pca import PCA

        # Ajusta o PCA para obter todos os autovalores
        selector = PCA()
        selector.fit(self.image)

        recommendations = {}

        print("\nSELEÇÃO AUTOMÁTICA DE COMPONENTES")
        print("----------------------------------")

        for target in targets:

            k = selector.components_for_variance(target)

            recommendations[target] = k

            print(
                f"Meta de {target}% de variância: "
                f"{k} componentes"
            )

        # Evita repetir experimentos quando duas metas
        # resultam no mesmo número de componentes
        components = sorted(set(recommendations.values()))

        self.run(components)

        return recommendations
