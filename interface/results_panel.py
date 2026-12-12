
import csv
import numpy as np

from PySide6.QtCore import Qt

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QFrame, QPushButton,
    QLineEdit, QTableWidget,
    QTableWidgetItem, QHeaderView,
    QFileDialog, QMessageBox
)

from core.metrics import ImageMetrics


class ResultsPanel(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.pca = None
        self.original = None
        self.results = []

        self.create_ui()

    def create_ui(self):

        layout = QVBoxLayout(self)
        layout.setSpacing(15)

        title = QLabel("Análise de Resultados")
        title.setObjectName("sectionTitle")

        description = QLabel(
            "Compare a qualidade da reconstrução "
            "e a redução de dados para diferentes "
            "quantidades de componentes principais."
        )

        description.setObjectName("description")
        description.setWordWrap(True)

        layout.addWidget(title)
        layout.addWidget(description)

        # Indicadores
        cards = QHBoxLayout()

        self.dimension_value = self.create_card(
            cards, "Dimensão original"
        )

        self.pixels_value = self.create_card(
            cards, "Total de pixels"
        )

        self.k95_value = self.create_card(
            cards, "Componentes para 95%"
        )

        self.reduction_value = self.create_card(
            cards, "Redução para 95%"
        )

        layout.addLayout(cards)

        # Controles
        controls = QHBoxLayout()

        controls.addWidget(
            QLabel("Componentes (k):")
        )

        self.components_input = QLineEdit()

        self.components_input.setPlaceholderText(
            "Exemplo: 1, 5, 10, 25, 50, 100"
        )

        self.components_input.setEnabled(False)

        controls.addWidget(
            self.components_input, 1
        )

        self.run_button = QPushButton(
            "Executar análise"
        )

        self.run_button.setEnabled(False)

        self.run_button.clicked.connect(
            self.run_analysis
        )

        controls.addWidget(self.run_button)

        self.export_button = QPushButton(
            "Exportar CSV"
        )

        self.export_button.setEnabled(False)

        self.export_button.clicked.connect(
            self.export_results
        )

        controls.addWidget(self.export_button)

        layout.addLayout(controls)

        # Tabela de resultados
        self.headers = [
            "Componentes (k)",
            "Variância (%)",
            "MSE",
            "RMSE",
            "PSNR (dB)",
            "Valores armazenados",
            "Redução (%)"
        ]

        self.table = QTableWidget()

        self.table.setColumnCount(
            len(self.headers)
        )

        self.table.setHorizontalHeaderLabels(
            self.headers
        )

        self.table.setAlternatingRowColors(True)

        self.table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        self.table.verticalHeader().setVisible(False)

        layout.addWidget(self.table, 1)

        # Resumo
        summary = QFrame()
        summary.setObjectName("contentCard")

        summary_layout = QVBoxLayout(summary)

        summary_title = QLabel("Conclusão da análise")
        summary_title.setObjectName("cardTitle")

        self.summary_label = QLabel(
            "Carregue uma imagem para iniciar."
        )

        self.summary_label.setWordWrap(True)
        self.summary_label.setObjectName("description")

        summary_layout.addWidget(summary_title)
        summary_layout.addWidget(self.summary_label)

        layout.addWidget(summary)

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

    def update_data(self, pca, matrix):

        self.clear_panel()

        self.pca = pca
        self.original = matrix

        height, width = matrix.shape

        self.dimension_value.setText(
            f"{height} × {width}"
        )

        self.pixels_value.setText(
            f"{height * width:,}".replace(",", ".")
        )

        components = [
            1, 5, 10, 25, 50, 100, 200, width
        ]

        if np.sum(pca.eigenvalues) > 0:

            k95 = pca.components_for_variance(95)

            self.k95_value.setText(str(k95))

            reduction = self.calculate_reduction(k95)

            self.reduction_value.setText(
                f"{reduction:.2f}%"
            )

            components.append(k95)

        else:

            self.k95_value.setText("N/A")
            self.reduction_value.setText("N/A")

        components = sorted(set(
            k for k in components
            if 1 <= k <= width
        ))

        self.components_input.setText(
            ", ".join(map(str, components))
        )

        self.components_input.setEnabled(True)
        self.run_button.setEnabled(True)

        self.summary_label.setText(
            "Selecione os componentes e execute a análise."
        )

    def calculate_reduction(self, k):

        height, width = self.original.shape

        original_values = height * width

        compressed_values = (
            height * k
            + width * k
            + width
        )

        return (
            1 - compressed_values / original_values
        ) * 100

    def run_analysis(self):

        if self.pca is None:
            return

        try:

            components = [
                int(value.strip())
                for value in
                self.components_input.text().split(",")
            ]

            components = sorted(set(components))

            height, width = self.original.shape

            if not components:
                raise ValueError(
                    "Informe pelo menos um componente."
                )

            if any(
                k < 1 or k > width
                for k in components
            ):
                raise ValueError(
                    f"Os componentes devem estar "
                    f"entre 1 e {width}."
                )

            results = []

            centered = (
                self.original - self.pca.mean
            )

            has_variance = (
                np.sum(self.pca.eigenvalues) > 0
            )

            cumulative = (
                self.pca.cumulative_variance()
            )

            for k in components:

                # Autovetores selecionados
                vectors = (
                    self.pca.eigenvectors[:, :k]
                )

                # Projeção
                reduced = centered @ vectors

                # Reconstrução
                reconstructed = (
                    reduced @ vectors.T
                    + self.pca.mean
                )

                reconstructed = np.rint(
                    np.clip(reconstructed, 0, 255)
                ).astype(np.uint8)

                # Métricas de qualidade
                metrics = ImageMetrics(
                    self.original,
                    reconstructed
                )

                variance = (
                    float(cumulative[k - 1])
                    if has_variance else None
                )

                compressed_values = (
                    height * k
                    + width * k
                    + width
                )

                result = {
                    "k": k,
                    "variance": variance,
                    "mse": metrics.mse(),
                    "rmse": metrics.rmse(),
                    "psnr": metrics.psnr(),
                    "compressed_values": compressed_values,
                    "reduction": self.calculate_reduction(k)
                }

                results.append(result)

            self.results = results

            self.update_table()
            self.update_summary()

            self.export_button.setEnabled(True)

        except Exception as error:

            QMessageBox.warning(
                self,
                "Erro na análise",
                str(error)
            )

    def update_table(self):

        self.table.setRowCount(
            len(self.results)
        )

        for row, result in enumerate(self.results):

            psnr = result["psnr"]
            variance = result["variance"]

            values = [
                str(result["k"]),
                f"{variance:.4f}"
                if variance is not None else "N/A",
                f"{result['mse']:.4f}",
                f"{result['rmse']:.4f}",
                f"{psnr:.2f}"
                if np.isfinite(psnr) else "∞",
                str(result["compressed_values"]),
                f"{result['reduction']:.2f}"
            ]

            for column, value in enumerate(values):

                item = QTableWidgetItem(value)

                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                self.table.setItem(
                    row, column, item
                )

    def update_summary(self):

        if not self.results:
            return

        candidates = [
            result
            for result in self.results
            if result["variance"] is not None
            and result["variance"] >= 95
            and result["reduction"] > 0
        ]

        if candidates:

            best = min(
                candidates,
                key=lambda result: result["k"]
            )

            self.summary_label.setText(
                f"Entre os valores testados, "
                f"k = {best['k']} oferece a maior "
                f"redução teórica preservando pelo "
                f"menos 95% da variância.\n\n"
                f"Variância: {best['variance']:.2f}% | "
                f"Redução: {best['reduction']:.2f}% | "
                f"PSNR: {best['psnr']:.2f} dB"
            )

        else:

            self.summary_label.setText(
                "Nenhum dos componentes testados "
                "atingiu simultaneamente a meta de "
                "95% de variância e redução positiva. "
                "Para imagens sem variância, "
                "essa meta não se aplica."
            )

    def export_results(self):

        if not self.results:
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar resultados",
            "resultados_pca.csv",
            "Arquivo CSV (*.csv)"
        )

        if not path:
            return

        if not path.lower().endswith(".csv"):
            path += ".csv"

        try:

            with open(
                path,
                "w",
                newline="",
                encoding="utf-8-sig"
            ) as file:

                writer = csv.writer(
                    file, delimiter=";"
                )

                writer.writerow(self.headers)

                for row in range(
                    self.table.rowCount()
                ):

                    writer.writerow([
                        self.table.item(row, col)
                        .text().replace(".", ",")
                        for col in range(
                            self.table.columnCount()
                        )
                    ])

            QMessageBox.information(
                self,
                "Exportação concluída",
                "Resultados exportados com sucesso!"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Erro na exportação",
                str(error)
            )

    def clear_panel(self):

        self.pca = None
        self.original = None
        self.results = []

        self.table.setRowCount(0)

        self.components_input.clear()
        self.components_input.setEnabled(False)

        self.run_button.setEnabled(False)
        self.export_button.setEnabled(False)

        self.dimension_value.setText("--")
        self.pixels_value.setText("--")
        self.k95_value.setText("--")
        self.reduction_value.setText("--")

        self.summary_label.setText(
            "Carregue uma imagem para iniciar."
        )
