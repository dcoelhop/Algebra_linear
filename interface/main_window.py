from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFrame, QStackedWidget,
    QSizePolicy
)
from PySide6.QtCore import Qt

from interface.image_panel import ImagePanel
from interface.eigenvalue_panel import EigenvaluePanel
from interface.eigenvector_panel import EigenvectorPanel
from interface.projection_panel import ProjectionPanel
from interface.reconstruction_panel import ReconstructionPanel
from interface.results_panel import ResultsPanel

from core.pca import PCA


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.pca_model = None
        self.original_matrix = None

        self.setWindowTitle("Image Compression Lab | PCA")
        self.resize(1400, 850)
        self.setMinimumSize(1100, 700)

        self.setup_ui()
        self.apply_styles()

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.sidebar = self.create_sidebar()
        main_layout.addWidget(self.sidebar)

        content_container = QWidget()
        content_layout = QVBoxLayout(content_container)
        content_layout.setContentsMargins(30, 25, 30, 25)
        content_layout.setSpacing(20)

        self.header = self.create_header()
        content_layout.addWidget(self.header)

        self.pages = QStackedWidget()
        content_layout.addWidget(self.pages)

        self.create_pages()
        main_layout.addWidget(content_container, 1)

    # -------------------------------------------------
    # MENU LATERAL
    # -------------------------------------------------

    def create_sidebar(self):
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(245)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(18, 25, 18, 20)
        layout.setSpacing(12)

        title = QLabel("IMAGE LAB")
        title.setObjectName("logo")

        subtitle = QLabel("PCA • Álgebra Linear")
        subtitle.setObjectName("subtitle")

        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(30)

        self.navigation_buttons = []

        menu_items = [
            ("Visão Geral", 0),
            ("Imagem e Matrizes", 1),
            ("Autovalores", 2),
            ("Autovetores", 3),
            ("Projeção PCA", 4),
            ("Reconstrução", 5),
            ("Análise de Resultados", 6),
        ]

        for name, index in menu_items:
            button = QPushButton(name)
            button.setObjectName("navButton")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(
                lambda checked=False, i=index: self.change_page(i)
            )
            layout.addWidget(button)
            self.navigation_buttons.append(button)

        layout.addStretch()

        footer = QLabel("IMAGE COMPRESSION LAB\nVersão 1.0")
        footer.setObjectName("footer")
        layout.addWidget(footer)

        return sidebar

    # -------------------------------------------------
    # CABEÇALHO
    # -------------------------------------------------

    def create_header(self):
        header = QFrame()
        header.setObjectName("header")

        layout = QHBoxLayout(header)
        layout.setContentsMargins(0, 0, 0, 10)

        self.page_title = QLabel("Visão Geral")
        self.page_title.setObjectName("pageTitle")

        description = QLabel(
            "Redução dimensional de imagens utilizando PCA"
        )
        description.setObjectName("description")

        left_layout = QVBoxLayout()
        left_layout.addWidget(self.page_title)
        left_layout.addWidget(description)

        layout.addLayout(left_layout)
        layout.addStretch()

        self.status_label = QLabel("● Sistema pronto")
        self.status_label.setObjectName("status")
        layout.addWidget(self.status_label)

        return header

    # -------------------------------------------------
    # CRIAÇÃO DAS PÁGINAS
    # -------------------------------------------------

    
    def create_pages(self):

        page_names = [
            "Visão Geral",
            "Imagem e Matrizes",
            "Autovalores",
            "Autovetores",
            "Projeção PCA",
            "Reconstrução",
            "Análise de Resultados",
        ]

        self.image_panel = None
        self.eigenvalue_panel = None
        self.eigenvector_panel = None
        self.projection_panel = None
        self.reconstruction_panel = None
        self.results_panel = None

        for name in page_names:

            if name == "Imagem e Matrizes":

                self.image_panel = ImagePanel()

                self.image_panel.matrix_loaded.connect(
                    self.process_image
                )

                self.pages.addWidget(self.image_panel)

                continue

            if name == "Autovalores":

                self.eigenvalue_panel = EigenvaluePanel()

                self.pages.addWidget(
                    self.eigenvalue_panel
                )

                continue

            if name == "Autovetores":

                self.eigenvector_panel = EigenvectorPanel()

                self.pages.addWidget(
                    self.eigenvector_panel
                )

                continue

            if name == "Projeção PCA":

                self.projection_panel = ProjectionPanel()

                self.pages.addWidget(
                    self.projection_panel
                )

                continue

            if name == "Reconstrução":

                self.reconstruction_panel = ReconstructionPanel()

                self.pages.addWidget(
                    self.reconstruction_panel
                )

                continue

            if name == "Análise de Resultados":

                self.results_panel = ResultsPanel()

                self.pages.addWidget(
                    self.results_panel
                )

                continue

            page = QWidget()

            layout = QVBoxLayout(page)

            layout.setContentsMargins(0, 10, 0, 0)
            layout.setSpacing(20)

            if name == "Visão Geral":

                self.create_dashboard(layout)

            else:

                self.create_placeholder(layout, name)

            self.pages.addWidget(page)

        self.projection_panel.k_spin.valueChanged.connect(
            self.reconstruction_panel.k_spin.setValue
        )

        self.reconstruction_panel.k_spin.valueChanged.connect(
            self.projection_panel.k_spin.setValue
        )

        # -------------------------------------------------
        # PROCESSAMENTO PCA
        # -------------------------------------------------

    
    def process_image(self, matrix):

        self.status_label.setText(
            "● Calculando PCA..."
        )

        self.status_label.setStyleSheet(
            "color: #FBBF24;"
        )

        try:

            self.original_matrix = matrix

            self.pca_model = PCA()

            self.pca_model.fit(matrix)

            # Atualiza a tabela de autovalores
            self.eigenvalue_panel.update_data(
                self.pca_model
            )

            # Atualiza a matriz de autovetores
            self.eigenvector_panel.update_data(
                self.pca_model
            )

            self.projection_panel.update_data(
                self.pca_model,
                matrix
            )

            self.reconstruction_panel.update_data(
                self.pca_model,
                matrix
            )

            self.results_panel.update_data(
                self.pca_model,
                matrix
            )
            
            self.status_label.setText(
                "● PCA calculado"
            )

            self.status_label.setStyleSheet(
                "color: #4ADE80;"
            )

        except Exception as error:

            self.pca_model = None

            self.eigenvalue_panel.clear_panel()
            self.eigenvector_panel.clear_panel()
            self.projection_panel.clear_panel()
            self.reconstruction_panel.clear_panel()
            self.results_panel.clear_panel()

            self.status_label.setText(
                "● Erro no processamento"
            )

            self.status_label.setStyleSheet(
                "color: #F87171;"
            )

            print("Erro ao executar PCA:", error)

    # -------------------------------------------------
    # DASHBOARD INICIAL
    # -------------------------------------------------

    def create_dashboard(self, layout):
        welcome = QLabel("Bem-vindo ao Image Compression Lab")
        welcome.setObjectName("sectionTitle")

        explanation = QLabel(
            "Explore como os autovalores e autovetores permitem "
            "representar imagens em dimensões reduzidas."
        )
        explanation.setObjectName("description")
        explanation.setWordWrap(True)

        layout.addWidget(welcome)
        layout.addWidget(explanation)

        cards_layout = QHBoxLayout()
        cards_layout.setSpacing(15)

        cards = [
            ("Imagem original", "Não carregada"),
            ("Componentes PCA", "--"),
            ("Variância explicada", "--"),
            ("Redução dimensional", "--"),
        ]

        for title, value in cards:
            cards_layout.addWidget(self.create_card(title, value))

        layout.addLayout(cards_layout)

        info_card = QFrame()
        info_card.setObjectName("contentCard")

        info_layout = QVBoxLayout(info_card)
        info_layout.setContentsMargins(25, 25, 25, 25)
        info_layout.setSpacing(15)

        info_title = QLabel("Etapas da análise")
        info_title.setObjectName("cardTitle")

        steps = [
            "01  Carregar uma imagem e visualizar sua matriz de pixels.",
            "02  Calcular a matriz de covariância.",
            "03  Encontrar autovalores e autovetores.",
            "04  Selecionar os componentes principais.",
            "05  Projetar e reconstruir a imagem.",
            "06  Avaliar a variância preservada e o erro.",
        ]

        info_layout.addWidget(info_title)

        for step in steps:
            label = QLabel(step)
            label.setObjectName("stepLabel")
            info_layout.addWidget(label)

        layout.addWidget(info_card)
        layout.addStretch()

    # -------------------------------------------------
    # CARTÕES DE INDICADORES
    # -------------------------------------------------

    def create_card(self, title, value):
        card = QFrame()
        card.setObjectName("metricCard")
        card.setMinimumHeight(115)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 18, 18, 18)

        title_label = QLabel(title)
        title_label.setObjectName("metricTitle")

        value_label = QLabel(value)
        value_label.setObjectName("metricValue")

        layout.addWidget(title_label)
        layout.addStretch()
        layout.addWidget(value_label)

        return card

    # -------------------------------------------------
    # PÁGINAS TEMPORÁRIAS
    # -------------------------------------------------

    def create_placeholder(self, layout, name):
        title = QLabel(name)
        title.setObjectName("sectionTitle")

        description = QLabel(
            f"Área destinada à visualização e análise de {name.lower()}."
        )
        description.setObjectName("description")

        panel = QFrame()
        panel.setObjectName("contentCard")
        panel.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        panel_layout = QVBoxLayout(panel)
        panel_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        message = QLabel("Módulo em desenvolvimento")
        message.setObjectName("placeholder")
        panel_layout.addWidget(message)

        layout.addWidget(title)
        layout.addWidget(description)
        layout.addWidget(panel)

    # -------------------------------------------------
    # NAVEGAÇÃO
    # -------------------------------------------------

    def change_page(self, index):
        self.pages.setCurrentIndex(index)

        titles = [
            "Visão Geral",
            "Imagem e Matrizes",
            "Autovalores",
            "Autovetores",
            "Projeção PCA",
            "Reconstrução",
            "Análise de Resultados",
        ]

        self.page_title.setText(titles[index])

        for i, button in enumerate(self.navigation_buttons):
            button.setProperty("active", i == index)
            button.style().unpolish(button)
            button.style().polish(button)

    # -------------------------------------------------
    # ESTILIZAÇÃO
    # -------------------------------------------------

    def apply_styles(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #10141E;
            }

            QWidget {
                color: #E5E7EB;
                font-family: 'Segoe UI';
                font-size: 13px;
            }

            #sidebar {
                background-color: #171D2A;
                border-right: 1px solid #293244;
            }

            #logo {
                font-size: 21px;
                font-weight: bold;
                color: #FFFFFF;
            }

            #subtitle {
                color: #8994A8;
                font-size: 11px;
            }

            #navButton {
                text-align: left;
                padding: 13px;
                border-radius: 7px;
                background-color: transparent;
                color: #AAB4C5;
                border: none;
            }

            #navButton:hover {
                background-color: #252E40;
                color: white;
            }

            #navButton[active="true"] {
                background-color: #263D63;
                color: #70A5FF;
                font-weight: bold;
            }

            #footer {
                color: #667085;
                font-size: 10px;
            }

            #pageTitle {
                font-size: 25px;
                font-weight: bold;
                color: #FFFFFF;
            }

            #description {
                color: #929DB0;
                font-size: 13px;
            }

            #status {
                color: #4ADE80;
                font-size: 12px;
            }

            #sectionTitle {
                font-size: 21px;
                font-weight: bold;
                color: #FFFFFF;
            }

            #metricCard, #contentCard {
                background-color: #1A2231;
                border: 1px solid #29364A;
                border-radius: 10px;
            }

            #metricTitle {
                color: #9BA8BC;
                font-size: 12px;
            }

            #metricValue {
                color: #70A5FF;
                font-size: 23px;
                font-weight: bold;
            }

            #cardTitle {
                font-size: 17px;
                font-weight: bold;
                color: #FFFFFF;
            }

            #stepLabel {
                color: #C1CAD8;
                padding: 5px;
            }

            #placeholder {
                color: #78869C;
                font-size: 18px;
            }

            QTableWidget, QTableView {
                background-color: #1A2231;
                alternate-background-color: #202B3D;
                color: #E5E7EB;
                gridline-color: #354155;
                border: 1px solid #29364A;
                border-radius: 6px;
                selection-background-color: #263D63;
                selection-color: #FFFFFF;
            }

            QHeaderView::section {
                background-color: #263D63;
                color: #70A5FF;
                padding: 8px;
                border: 1px solid #354155;
                font-weight: bold;
            }

            QTableCornerButton::section {
                background-color: #263D63;
                border: 1px solid #354155;
            }
            QLineEdit, QSpinBox {
                background-color: #1A2231;
                color: #E5E7EB;
                border: 1px solid #354155;
                border-radius: 6px;
                padding: 8px;
                font-size: 13px;
            }

            QLineEdit:focus, QSpinBox:focus {
                border: 1px solid #70A5FF;
            }

            QPushButton {
                background-color: #263D63;
                color: #70A5FF;
                border: none;
                border-radius: 6px;
                padding: 10px 15px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #34517F;
                color: white;
            }

            QPushButton:disabled {
                background-color: #202735;
                color: #667085;
            }
        """)
