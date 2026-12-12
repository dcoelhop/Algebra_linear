
import numpy as np

from PySide6.QtCore import Qt

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QFrame, QSpinBox,
    QTableView, QHeaderView
)

from interface.eigenvector_panel import MatrixModel


class ProjectionPanel(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.pca = None
        self.original = None
        self.selected_vectors = None
        self.reduced = None

        self.create_ui()

    def create_ui(self):

        layout = QVBoxLayout(self)
        layout.setSpacing(15)

        title = QLabel("Projeção PCA")
        title.setObjectName("sectionTitle")

        description = QLabel(
            "Selecione os componentes principais "
            "para realizar a redução dimensional."
        )

        description.setObjectName("description")
        description.setWordWrap(True)

        layout.addWidget(title)
        layout.addWidget(description)

        # Seletor de componentes
        controls = QHBoxLayout()

        controls.addWidget(
            QLabel("Número de componentes (k):")
        )

        self.k_spin = QSpinBox()
        self.k_spin.setRange(1, 1)
        self.k_spin.setEnabled(False)

        self.k_spin.valueChanged.connect(
            self.calculate_projection
        )

        controls.addWidget(self.k_spin)
        controls.addStretch()

        layout.addLayout(controls)

        # Indicadores
        cards = QHBoxLayout()

        self.original_value = self.create_card(
            cards, "Matriz original"
        )

        self.reduced_value = self.create_card(
            cards, "Matriz reduzida"
        )

        self.variance_value = self.create_card(
            cards, "Variância preservada"
        )

        self.reduction_value = self.create_card(
            cards, "Redução dimensional"
        )

        layout.addLayout(cards)

        formula = QLabel("Z = (X − μ) × Vₖ")
        formula.setObjectName("sectionTitle")

        formula.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        layout.addWidget(formula)

        # Matrizes
        matrices = QHBoxLayout()

        self.vector_model = MatrixModel()
        self.reduced_model = MatrixModel()

        matrices.addWidget(
            self.create_matrix_panel(
                "Autovetores selecionados (Vₖ)",
                self.vector_model
            ),
            1
        )

        matrices.addWidget(
            self.create_matrix_panel(
                "Matriz projetada (Z)",
                self.reduced_model
            ),
            1
        )

        layout.addLayout(matrices, 1)

    def create_card(self, parent_layout, title):

        card = QFrame()
        card.setObjectName("metricCard")

        layout = QVBoxLayout(card)

        title_label = QLabel(title)
        title_label.setObjectName("metricTitle")

        value_label = QLabel("--")
        value_label.setObjectName("metricValue")

        layout.addWidget(title_label)
        layout.addWidget(value_label)

        parent_layout.addWidget(card)

        return value_label

    def create_matrix_panel(self, title, model):

        panel = QFrame()
        panel.setObjectName("contentCard")

        layout = QVBoxLayout(panel)

        label = QLabel(title)
        label.setObjectName("cardTitle")

        table = QTableView()
        table.setModel(model)
        table.setAlternatingRowColors(True)

        table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )

        table.horizontalHeader().setDefaultSectionSize(
            100
        )

        layout.addWidget(label)
        layout.addWidget(table)

        return panel

    def update_data(self, pca, matrix):

        self.pca = pca
        self.original = matrix

        height, width = matrix.shape

        self.k_spin.blockSignals(True)

        self.k_spin.setRange(1, width)

        self.k_spin.setValue(
            min(10, width)
        )

        self.k_spin.setEnabled(True)

        self.k_spin.blockSignals(False)

        self.calculate_projection()

    def calculate_projection(self, *args):

        if self.pca is None:
            return

        k = self.k_spin.value()

        height, width = self.original.shape

        # Seleciona os k primeiros autovetores
        self.selected_vectors = (
            self.pca.eigenvectors[:, :k]
        )

        # Centraliza a matriz original
        centered = (
            self.original - self.pca.mean
        )

        # Projeção PCA
        self.reduced = (
            centered @ self.selected_vectors
        )

        # Variância preservada
        variance = np.sum(
            self.pca.explained_variance_ratio[:k]
        ) * 100

        # Redução dimensional
        reduction = (1 - k / width) * 100

        self.original_value.setText(
            f"{height} × {width}"
        )

        self.reduced_value.setText(
            f"{height} × {k}"
        )

        if np.sum(self.pca.eigenvalues) > 0:
            self.variance_value.setText(
                f"{variance:.2f}%"
            )
        else:
            self.variance_value.setText("N/A")

        self.reduction_value.setText(
            f"{reduction:.2f}%"
        )

        # Atualiza as tabelas
        self.vector_model.update_matrix(
            self.selected_vectors
        )

        self.reduced_model.update_matrix(
            self.reduced
        )

    def clear_panel(self):

        self.pca = None
        self.original = None
        self.selected_vectors = None
        self.reduced = None

        self.k_spin.setEnabled(False)

        self.vector_model.update_matrix(
            np.empty((0, 0))
        )

        self.reduced_model.update_matrix(
            np.empty((0, 0))
        )

        self.original_value.setText("--")
        self.reduced_value.setText("--")
        self.variance_value.setText("--")
        self.reduction_value.setText("--")

    def get_projection(self):

        return self.reduced

    def get_selected_vectors(self):

        return self.selected_vectors

    def get_components(self):

        return self.k_spin.value()
