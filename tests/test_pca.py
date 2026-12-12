
import numpy as np

from core.pca import PCA


# Matriz de dados
X = np.array([
    [10, 12, 14],
    [12, 14, 16],
    [14, 16, 18],
    [16, 18, 20],
    [18, 20, 22]
], dtype=float)


# PCA com apenas uma componente
pca = PCA(n_components=1)

# Redução dimensional
Z = pca.fit_transform(X)

# Reconstrução
X_reconstruido = pca.inverse_transform(Z)


print("Dados originais:")
print(X)

print("\nAutovalores:")
print(pca.eigenvalues)

print("\nAutovetores:")
print(pca.eigenvectors)

print("\nDados reduzidos:")
print(Z)

print("\nDados reconstruídos:")
print(X_reconstruido)

print("\nVariância preservada:")
print(pca.explained_variance() * 100, "%")

# Erro médio quadrático
mse = np.mean((X - X_reconstruido) ** 2)

print("\nErro de reconstrução:")
print(mse)
