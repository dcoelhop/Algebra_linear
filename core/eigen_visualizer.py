
import numpy as np
import matplotlib.pyplot as plt


class EigenVisualizer:

    def __init__(self, pca):
        if pca.eigenvalues is None or pca.eigenvectors is None:
            raise RuntimeError(
                "O PCA precisa ser ajustado antes da visualização."
            )

        self.pca = pca
        self.eigenvalues = pca.eigenvalues
        self.eigenvectors = pca.eigenvectors
        self.variance_ratio = pca.explained_variance_ratio

    # ==========================================
    # 1. VISUALIZAR AUTOVALORES
    # ==========================================

    def plot_eigenvalues(self, top_n=30):

        n = min(top_n, len(self.eigenvalues))

        values = self.eigenvalues[:n]

        plt.figure(figsize=(10, 5))

        plt.bar(
            np.arange(1, n + 1),
            values
        )

        plt.title("Distribuição dos Autovalores")
        plt.xlabel("Componente principal")
        plt.ylabel("Autovalor")

        plt.xticks(np.arange(1, n + 1))
        plt.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.show()

    # ==========================================
    # 2. VARIÂNCIA EXPLICADA ACUMULADA
    # ==========================================

    def plot_cumulative_variance(self):

        cumulative = np.cumsum(
            self.variance_ratio
        ) * 100

        components = np.arange(
            1,
            len(cumulative) + 1
        )

        plt.figure(figsize=(10, 5))

        plt.plot(
            components,
            cumulative,
            marker=".",
            markersize=4
        )

        for target in [80, 85, 90, 95, 99]:
            plt.axhline(
                target,
                linestyle="--",
                alpha=0.5,
                label=f"{target}%"
            )

        plt.title("Variância Explicada Acumulada")
        plt.xlabel("Número de componentes")
        plt.ylabel("Variância acumulada (%)")

        plt.ylim(0, 101)
        plt.legend()
        plt.grid(alpha=0.3)

        plt.tight_layout()
        plt.show()

    # ==========================================
    # 3. VISUALIZAR AUTOVETORES
    # ==========================================

    def plot_eigenvectors(self, n_vectors=5):

        n = min(
            n_vectors,
            self.eigenvectors.shape[1]
        )

        positions = np.arange(
            self.eigenvectors.shape[0]
        )

        fig, axes = plt.subplots(
            n,
            1,
            figsize=(12, 2.5 * n),
            squeeze=False
        )

        for i in range(n):

            vector = self.eigenvectors[:, i]

            axes[i, 0].plot(
                positions,
                vector
            )

            axes[i, 0].set_title(
                f"Autovetor {i + 1} "
                f"(Autovalor: {self.eigenvalues[i]:.4f})"
            )

            axes[i, 0].set_xlabel(
                "Posição horizontal do pixel"
            )

            axes[i, 0].set_ylabel(
                "Valor do autovetor"
            )

            axes[i, 0].grid(alpha=0.3)

        plt.tight_layout()
        plt.show()

    # ==========================================
    # 4. RESUMO NUMÉRICO
    # ==========================================

    def print_eigen_information(self, top_n=10):

        n = min(top_n, len(self.eigenvalues))

        cumulative = np.cumsum(
            self.variance_ratio
        ) * 100

        print("\nANÁLISE DOS AUTOVALORES")
        print("--------------------------------")

        print(
            f"{'Componente':<15}"
            f"{'Autovalor':<20}"
            f"{'Variância (%)':<15}"
            f"{'Acumulada (%)'}"
        )

        for i in range(n):

            print(
                f"{i + 1:<15}"
                f"{self.eigenvalues[i]:<20.4f}"
                f"{self.variance_ratio[i] * 100:<15.4f}"
                f"{cumulative[i]:.4f}"
            )
