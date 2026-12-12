
import numpy as np

from PIL import Image

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QFrame, QSpinBox,
    QPushButton, QFileDialog,
    QMessageBox, QSizePolicy
)

from core.metrics import ImageMetrics
from core.compression import PCACompression 


class ReconstructionPanel(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.pca = None
        self.original = None
        self.reconstructed = None

        self.create_ui()

    def create_ui(self):

        layout = QVBoxLayout(self)
        layout.setSpacing(15)

        title = QLabel("Reconstrução da Imagem")
        title.setObjectName("sectionTitle")

        description = QLabel(
            "Reconstrua a imagem utilizando os "
            "componentes principais selecionados."
        )

        description.setObjectName("description")
        description.setWordWrap(True)

        layout.addWidget(title)
        layout.addWidget(description)

        # Controles
        controls = QHBoxLayout()

        controls.addWidget(
            QLabel("Número de componentes (k):")
        )

        self.k_spin = QSpinBox()
        self.k_spin.setRange(1, 1)
        self.k_spin.setEnabled(False)

        self.k_spin.valueChanged.connect(
            self.reconstruct_image
        )

        controls.addWidget(self.k_spin)
        controls.addStretch()

        self.save_button = QPushButton(
            "Salvar imagem reconstruída"
        )

        self.save_button.setEnabled(False)

        self.save_button.clicked.connect(
            self.save_image
        )

        controls.addWidget(self.save_button)

        self.compress_button = QPushButton(
            "Comprimir e salvar PCA"
        )

        self.compress_button.setEnabled(False)

        self.compress_button.clicked.connect(
            self.compress_image
        )

        controls.addWidget(self.compress_button)

        self.open_button = QPushButton(
            "Abrir arquivo comprimido"
        )

        self.open_button.clicked.connect(
            self.open_compressed
        )

        controls.addWidget(self.open_button)

        layout.addLayout(controls)

        # Fórmula matemática
        formula = QLabel("X̂ = Z × Vₖᵀ + μ")

        formula.setObjectName("sectionTitle")

        formula.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        layout.addWidget(formula)

        # Indicadores
        cards = QHBoxLayout()

        self.variance_value = self.create_card(
            cards, "Variância preservada"
        )

        self.mse_value = self.create_card(
            cards, "MSE"
        )

        self.psnr_value = self.create_card(
            cards, "PSNR"
        )

        self.reduction_value = self.create_card(
            cards, "Redução teórica"
        )

        layout.addLayout(cards)

        # Visualização das imagens
        images = QHBoxLayout()

        original_panel, self.original_preview = (
            self.create_image_panel("Imagem original")
        )

        reconstructed_panel, self.reconstructed_preview = (
            self.create_image_panel("Imagem reconstruída")
        )

        images.addWidget(original_panel, 1)
        images.addWidget(reconstructed_panel, 1)

        layout.addLayout(images, 1)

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

    def create_image_panel(self, title):

        panel = QFrame()
        panel.setObjectName("contentCard")

        layout = QVBoxLayout(panel)

        title_label = QLabel(title)
        title_label.setObjectName("cardTitle")

        preview = QLabel("Nenhuma imagem carregada")

        preview.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        preview.setMinimumSize(250, 250)

        preview.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Ignored
        )

        layout.addWidget(title_label)
        layout.addWidget(preview, 1)

        return panel, preview

    def update_data(self, pca, matrix):

        self.pca = pca
        self.original = matrix

        height, width = matrix.shape

        self.k_spin.blockSignals(True)

        self.k_spin.setRange(1, width)
        self.k_spin.setValue(min(10, width))
        self.k_spin.setEnabled(True)

        self.k_spin.blockSignals(False)

        self.reconstruct_image()

    def reconstruct_image(self, *args):

        if self.pca is None:
            return

        k = self.k_spin.value()

        height, width = self.original.shape

        # Seleciona os autovetores
        vectors = self.pca.eigenvectors[:, :k]

        # Centraliza a imagem
        centered = self.original - self.pca.mean

        # Projeção PCA
        reduced = centered @ vectors

        # Reconstrução
        reconstructed = (
            reduced @ vectors.T
            + self.pca.mean
        )

        # Limita os pixels ao intervalo válido
        self.reconstructed = np.rint(
            np.clip(reconstructed, 0, 255)
        ).astype(np.uint8)

        # Calcula as métricas
        metrics = ImageMetrics(
            self.original,
            self.reconstructed
        )

        mse = metrics.mse()
        psnr = metrics.psnr()

        variance = np.sum(
            self.pca.explained_variance_ratio[:k]
        ) * 100

        original_values = height * width

        compressed_values = (
            height * k
            + width * k
            + width
        )

        reduction = (
            1 - compressed_values / original_values
        ) * 100

        # Atualiza os indicadores
        if np.sum(self.pca.eigenvalues) > 0:

            self.variance_value.setText(
                f"{variance:.2f}%"
            )

        else:
            self.variance_value.setText("N/A")

        self.mse_value.setText(
            f"{mse:.4f}"
        )

        if np.isinf(psnr):

            self.psnr_value.setText("∞ dB")

        else:

            self.psnr_value.setText(
                f"{psnr:.2f} dB"
            )

        self.reduction_value.setText(
            f"{reduction:.2f}%"
        )

        self.update_previews()

        self.save_button.setEnabled(True)

        self.compress_button.setEnabled(True)

    def show_image(self, matrix, label):

        matrix = np.ascontiguousarray(
            np.clip(matrix, 0, 255),
            dtype=np.uint8
        )

        height, width = matrix.shape

        image = QImage(
            matrix.data,
            width,
            height,
            matrix.strides[0],
            QImage.Format.Format_Grayscale8
        ).copy()

        pixmap = QPixmap.fromImage(image)

        scaled = pixmap.scaled(
            label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        label.setPixmap(scaled)

    def update_previews(self):

        if self.original is not None:

            self.show_image(
                self.original,
                self.original_preview
            )

        if self.reconstructed is not None:

            self.show_image(
                self.reconstructed,
                self.reconstructed_preview
            )

    def resizeEvent(self, event):

        super().resizeEvent(event)

        self.update_previews()

    def save_image(self):

        if self.reconstructed is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Salvar imagem reconstruída",
            "imagem_reconstruida.png",
            "Imagem PNG (*.png)"
        )

        if not path:
            return

        if not path.lower().endswith(".png"):
            path += ".png"

        try:

            image = Image.fromarray(
                self.reconstructed
            )

            image.save(path, format="PNG")

            QMessageBox.information(
                self,
                "Imagem salva",
                "Imagem salva com sucesso!"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Erro",
                str(error)
            )

    
    def compress_image(self):

        if self.pca is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Salvar imagem comprimida",
            "imagem_comprimida.npz",
            "Arquivo PCA (*.npz)"
        )

        if not path:
            return

        try:

            result = PCACompression.compress(
                self.original,
                self.pca,
                self.k_spin.value(),
                path
            )

            original = PCACompression.format_size(
                result["original_size"]
            )

            compressed = PCACompression.format_size(
                result["compressed_size"]
            )

            reduction = result["reduction"]
            ratio = result["ratio"]
            k = result["components"]

            message = (
                f"Componentes utilizados: {k}\n\n"
                f"Imagem bruta: {original}\n"
                f"Arquivo comprimido: {compressed}\n"
                f"Redução real: {reduction:.2f}%\n"
                f"Razão de compressão: {ratio:.2f}:1\n\n"
                f"Arquivo salvo em:\n{result['path']}"
            )

            if reduction <= 0:

                message += (
                    "\n\nA representação PCA não "
                    "reduziu o tamanho em bytes. "
                    "Experimente utilizar menos componentes."
                )

            QMessageBox.information(
                self,
                "Compressão concluída",
                message
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Erro na compressão",
                str(error)
            )


    def open_compressed(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Abrir imagem comprimida",
            "",
            "Arquivo PCA (*.npz)"
        )

        if not path:
            return

        try:

            reconstructed = (
                PCACompression.decompress(path)
            )

            # Limpa os dados anteriores
            self.clear_panel()

            self.reconstructed = reconstructed

            self.original_preview.setText(
                "Imagem original indisponível"
            )

            self.show_image(
                self.reconstructed,
                self.reconstructed_preview
            )

            self.save_button.setEnabled(True)

            height, width = (
                self.reconstructed.shape
            )

            QMessageBox.information(
                self,
                "Descompressão concluída",
                f"Imagem recuperada com sucesso!\n\n"
                f"Dimensão: {height} × {width}"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Erro na descompressão",
                str(error)
            )


    def clear_panel(self):

        self.pca = None
        self.original = None
        self.reconstructed = None
        

        self.k_spin.setEnabled(False)
        self.save_button.setEnabled(False)
        self.compress_button.setEnabled(False)

        self.original_preview.clear()
        self.reconstructed_preview.clear()

        self.original_preview.setText(
            "Nenhuma imagem carregada"
        )

        self.reconstructed_preview.setText(
            "Nenhuma imagem carregada"
        )

        self.variance_value.setText("--")
        self.mse_value.setText("--")
        self.psnr_value.setText("--")
        self.reduction_value.setText("--")
