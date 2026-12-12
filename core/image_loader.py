
from PIL import Image
import numpy as np
from pathlib import Path


class ImageLoader:

    def __init__(self):
        self.image = None
        self.matrix = None
        self.width = None
        self.height = None
        self.mode = None

    def load(self, image_path):
        """
        Carrega uma imagem a partir do caminho informado.
        """

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Imagem não encontrada: {image_path}"
            )

        # Abrir imagem e garantir que o arquivo seja carregado
        with Image.open(image_path) as img:
            self.image = img.convert("L")

        # Dimensões da imagem
        self.width, self.height = self.image.size

        self.mode = self.image.mode

        return self.image

    def to_matrix(self):
        """
        Converte a imagem para uma matriz NumPy.
        Cada elemento representa a intensidade de um pixel.
        """

        if self.image is None:
            raise RuntimeError("Carregue uma imagem primeiro.")

        self.matrix = np.asarray(
            self.image,
            dtype=np.float64
        )

        return self.matrix

    def get_info(self):
        """
        Retorna informações da imagem.
        """

        if self.matrix is None:
            raise RuntimeError(
                "Converta a imagem para matriz primeiro."
            )

        return {
            "width": self.width,
            "height": self.height,
            "channels": 1,
            "mode": self.mode,
            "shape": self.matrix.shape,
            "dtype": str(self.matrix.dtype),
            "min_pixel": float(np.min(self.matrix)),
            "max_pixel": float(np.max(self.matrix))
        }

    def normalize(self):
        """
        Normaliza os pixels para o intervalo [0, 1].
        """

        if self.matrix is None:
            raise RuntimeError(
                "Converta a imagem para matriz primeiro."
            )

        return self.matrix / 255.0

    def get_image(self):
        """
        Retorna a imagem original em escala de cinza.
        """

        return self.image

