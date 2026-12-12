
from PySide6.QtCore import Qt

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel,
    QTableWidget, QTableWidgetItem,
    QHeaderView
)


class EigenvaluePanel(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.create_ui()

    def create_ui(self):

        layout = QVBoxLayout(self)
        layout.setSpacing(15)

        title = QLabel("Autovalores")
        title.setObjectName("sectionTitle")

        description = QLabel(
            "Autovalores da matriz de covariância, "
            "ordenados de forma decrescente."
        )
        description.setObjectName("description")
        description.setWordWrap(True)

        self.info_label = QLabel(
            "Nenhuma imagem carregada."
        )
        self.info_label.setObjectName("metricValue")

        self.table = QTableWidget()

        self.table.setColumnCount(2)

        self.table.setHorizontalHeaderLabels([
            "Índice",
            "Autovalor (λ)"
        ])

        self.table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.table.setAlternatingRowColors(True)

        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        self.table.verticalHeader().setVisible(False)

        layout.addWidget(title)
        layout.addWidget(description)
        layout.addWidget(self.info_label)
        layout.addWidget(self.table, 1)

    def update_data(self, pca):

        eigenvalues = pca.eigenvalues

        self.table.setRowCount(len(eigenvalues))

        self.info_label.setText(
            f"Total de autovalores: {len(eigenvalues)}"
        )

        for i, value in enumerate(eigenvalues):

            index_item = QTableWidgetItem(
                f"λ{i + 1}"
            )

            value_item = QTableWidgetItem(
                f"{value:.8g}"
            )

            index_item.setTextAlignment(
                Qt.AlignmentFlag.AlignCenter
            )

            value_item.setTextAlignment(
                Qt.AlignmentFlag.AlignCenter
            )

            self.table.setItem(i, 0, index_item)
            self.table.setItem(i, 1, value_item)

    def clear_panel(self):

        self.table.setRowCount(0)

        self.info_label.setText(
            "Nenhuma imagem carregada."
        )
