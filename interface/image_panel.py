from io import BytesIO

import numpy as np
from PIL import Image

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QFrame, QTableWidget, QTableWidgetItem,
    QHeaderView, QMessageBox, QSizePolicy
)


class ImagePanel(QWidget):
    matrix_loaded = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.image = None
        self.image_matrix = None
        self.image_path = None

        self.create_ui()

    def create_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 10, 0, 0)
        main_layout.setSpacing(18)

        top_layout = QHBoxLayout()

        title = QLabel("Imagem e matriz de pixels")
        title.setObjectName("sectionTitle")

        self.load_button = QPushButton("Carregar imagem")
        self.load_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.load_button.clicked.connect(self.load_image)

        top_layout.addWidget(title)
        top_layout.addStretch()
        top_layout.addWidget(self.load_button)
        main_layout.addLayout(top_layout)

        self.file_label = QLabel("Nenhuma imagem carregada")
        self.file_label.setObjectName("description")
        self.file_label.setWordWrap(True)
        main_layout.addWidget(self.file_label)

        info_layout = QHBoxLayout()
        info_layout.setSpacing(12)

        self.width_value = self.create_info_card(info_layout, "Largura", "--")
        self.height_value = self.create_info_card(info_layout, "Altura", "--")
        self.dtype_value = self.create_info_card(info_layout, "Tipo de dado", "--")
        self.range_value = self.create_info_card(info_layout, "Intervalo de pixels", "--")

        main_layout.addLayout(info_layout)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(15)

        preview_frame = QFrame()
        preview_frame.setObjectName("contentCard")
        preview_layout = QVBoxLayout(preview_frame)

        preview_title = QLabel("Visualização da imagem")
        preview_title.setObjectName("cardTitle")

        self.image_preview = QLabel("Carregue uma imagem para visualizar")
        self.image_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_preview.setMinimumSize(350, 300)
        self.image_preview.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        preview_layout.addWidget(preview_title)
        preview_layout.addWidget(self.image_preview, 1)

        matrix_frame = QFrame()
        matrix_frame.setObjectName("contentCard")
        matrix_layout = QVBoxLayout(matrix_frame)

        matrix_title = QLabel("Matriz de pixels (amostra 15 × 15)")
        matrix_title.setObjectName("cardTitle")

        self.matrix_table = QTableWidget(0, 0)
        self.matrix_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.matrix_table.setAlternatingRowColors(True)
        self.matrix_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.matrix_table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )

        matrix_layout.addWidget(matrix_title)
        matrix_layout.addWidget(self.matrix_table)

        content_layout.addWidget(preview_frame, 1)
        content_layout.addWidget(matrix_frame, 1)
        main_layout.addLayout(content_layout, 1)

    def create_info_card(self, parent_layout, title, initial_value):
        card = QFrame()
        card.setObjectName("metricCard")
        card.setMinimumHeight(85)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)

        title_label = QLabel(title)
        title_label.setObjectName("metricTitle")

        value_label = QLabel(initial_value)
        value_label.setObjectName("metricValue")
        value_label.setWordWrap(True)

        layout.addWidget(title_label)
        layout.addWidget(value_label)

        parent_layout.addWidget(card)
        return value_label

    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar imagem",
            "",
            "Imagens (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )

        if not file_path:
            return

        try:
            with Image.open(file_path) as source:
                self.image = source.convert("L")

            self.image_path = file_path
            self.image_matrix = np.asarray(
                self.image,
                dtype=np.float64
            )

            self.update_image_info()
            self.update_image_preview()
            self.update_matrix_table()

            self.file_label.setText(file_path)

            # Envia a matriz para a janela principal executar o PCA.
            self.matrix_loaded.emit(self.image_matrix)

        except Exception as error:
            QMessageBox.critical(
                self,
                "Erro ao carregar imagem",
                f"Não foi possível abrir a imagem.\n\n{error}"
            )

    def update_image_info(self):
        height, width = self.image_matrix.shape

        self.width_value.setText(str(width))
        self.height_value.setText(str(height))
        self.dtype_value.setText(str(self.image_matrix.dtype))
        self.range_value.setText(
            f"{self.image_matrix.min():.0f} – "
            f"{self.image_matrix.max():.0f}"
        )

    def update_image_preview(self):
        if self.image is None:
            return

        buffer = BytesIO()
        self.image.save(buffer, format="PNG")

        pixmap = QPixmap()
        pixmap.loadFromData(buffer.getvalue(), "PNG")

        scaled = pixmap.scaled(
            self.image_preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self.image_preview.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.image is not None:
            self.update_image_preview()

    def update_matrix_table(self):
        if self.image_matrix is None:
            return

        rows = min(15, self.image_matrix.shape[0])
        columns = min(15, self.image_matrix.shape[1])

        self.matrix_table.clear()
        self.matrix_table.setRowCount(rows)
        self.matrix_table.setColumnCount(columns)

        self.matrix_table.setHorizontalHeaderLabels(
            [str(column) for column in range(columns)]
        )
        self.matrix_table.setVerticalHeaderLabels(
            [str(row) for row in range(rows)]
        )

        for row in range(rows):
            for column in range(columns):
                value = self.image_matrix[row, column]
                item = QTableWidgetItem(f"{value:.0f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.matrix_table.setItem(row, column, item)

    def get_matrix(self):
        return self.image_matrix

    def get_image_info(self):
        if self.image_matrix is None:
            return None

        height, width = self.image_matrix.shape

        return {
            "path": self.image_path,
            "width": width,
            "height": height,
            "shape": self.image_matrix.shape,
            "dtype": str(self.image_matrix.dtype),
            "min": float(self.image_matrix.min()),
            "max": float(self.image_matrix.max()),
        }
