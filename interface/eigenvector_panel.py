
import numpy as np

from PySide6.QtCore import (
    Qt, QAbstractTableModel, QModelIndex
)

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel,
    QTableView, QHeaderView
)


class MatrixModel(QAbstractTableModel):

    def __init__(self, matrix=None):
        super().__init__()

        if matrix is None:
            matrix = np.empty((0, 0))

        self.matrix = matrix

    def rowCount(self, parent=QModelIndex()):

        if parent.isValid():
            return 0

        return self.matrix.shape[0]

    def columnCount(self, parent=QModelIndex()):

        if parent.isValid():
            return 0

        return self.matrix.shape[1]

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):

        if not index.isValid():
            return None

        if role == Qt.ItemDataRole.DisplayRole:

            value = self.matrix[
                index.row(),
                index.column()
            ]

            return f"{value:.6f}"

        if role == Qt.ItemDataRole.TextAlignmentRole:

            return Qt.AlignmentFlag.AlignCenter

        return None

    def headerData(
        self,
        section,
        orientation,
        role=Qt.ItemDataRole.DisplayRole
    ):

        if role != Qt.ItemDataRole.DisplayRole:
            return None

        if orientation == Qt.Orientation.Horizontal:

            return f"v{section + 1}"

        return str(section + 1)

    def update_matrix(self, matrix):

        self.beginResetModel()

        self.matrix = matrix

        self.endResetModel()


class EigenvectorPanel(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.create_ui()

    def create_ui(self):

        layout = QVBoxLayout(self)
        layout.setSpacing(15)

        title = QLabel("Matriz de Autovetores")
        title.setObjectName("sectionTitle")

        description = QLabel(
            "Cada coluna da matriz representa um "
            "autovetor associado ao respectivo autovalor."
        )

        description.setObjectName("description")
        description.setWordWrap(True)

        self.info_label = QLabel(
            "Nenhuma imagem carregada."
        )

        self.info_label.setObjectName("metricValue")

        self.model = MatrixModel()

        self.table = QTableView()

        self.table.setModel(self.model)

        self.table.setAlternatingRowColors(True)

        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )

        self.table.horizontalHeader().setDefaultSectionSize(
            110
        )

        self.table.verticalHeader().setDefaultSectionSize(
            30
        )

        layout.addWidget(title)
        layout.addWidget(description)
        layout.addWidget(self.info_label)
        layout.addWidget(self.table, 1)

    def update_data(self, pca):

        eigenvectors = pca.eigenvectors

        rows, columns = eigenvectors.shape

        self.info_label.setText(
            f"Dimensão da matriz: {rows} × {columns}"
        )

        self.model.update_matrix(eigenvectors)

    def clear_panel(self):

        self.model.update_matrix(
            np.empty((0, 0))
        )

        self.info_label.setText(
            "Nenhuma imagem carregada."
        )
