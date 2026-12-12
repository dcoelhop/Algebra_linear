import numpy as np


class PCA:
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.mean = None
        self.eigenvalues = None
        self.eigenvectors = None
        self.components = None
        self.explained_variance_ratio = None

    def fit(self, X):
        """Calcula a PCA: linhas são observações e colunas são variáveis."""
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X deve ser uma matriz bidimensional.")
        if X.shape[0] < 2:
            raise ValueError("São necessárias pelo menos duas observações.")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contém valores inválidos.")

        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean
        covariance = np.cov(X_centered, rowvar=False)
        covariance = np.atleast_2d(covariance)

        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order], 0)
        eigenvectors = eigenvectors[:, order]

        self.eigenvalues = eigenvalues
        self.eigenvectors = eigenvectors

        total_variance = np.sum(eigenvalues)
        if total_variance > 0:
            self.explained_variance_ratio = eigenvalues / total_variance
        else:
            self.explained_variance_ratio = np.zeros_like(eigenvalues)

        k = len(eigenvalues) if self.n_components is None else self.n_components
        if not isinstance(k, (int, np.integer)):
            raise ValueError("n_components deve ser inteiro.")
        if not 1 <= k <= len(eigenvalues):
            raise ValueError("Número de componentes inválido.")

        self.n_components = k
        self.components = eigenvectors[:, :k]
        return self

    def transform(self, X):
        if self.components is None:
            raise RuntimeError("Execute fit antes de transform.")
        X = np.asarray(X, dtype=float)
        return (X - self.mean) @ self.components

    def inverse_transform(self, Z):
        if self.components is None:
            raise RuntimeError("Execute fit antes de reconstruir.")
        Z = np.asarray(Z, dtype=float)
        return Z @ self.components.T + self.mean

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def explained_variance(self):
        return np.sum(self.explained_variance_ratio[:self.n_components])

    def cumulative_variance(self):
        if self.explained_variance_ratio is None:
            raise RuntimeError("Execute fit() primeiro.")
        return np.cumsum(self.explained_variance_ratio) * 100

    def components_for_variance(self, target_variance):
        if self.explained_variance_ratio is None:
            raise RuntimeError("Execute fit() primeiro.")
        if not 0 < target_variance <= 100:
            raise ValueError(
                "A variância desejada deve estar entre 0 e 100."
            )
        if np.sum(self.eigenvalues) <= 0:
            raise ValueError(
                "Não é possível selecionar componentes: "
                "a imagem não apresenta variância."
            )

        cumulative = self.cumulative_variance()
        k = np.searchsorted(cumulative, target_variance, side="left") + 1
        return min(k, len(cumulative))
