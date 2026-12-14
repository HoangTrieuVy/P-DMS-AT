"""Small PyQt5 GUI to denoise an image with a median filter or the DMS model."""
import sys
import time

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel,
                             QLineEdit, QMessageBox, QPushButton, QSplitter, QVBoxLayout,
                             QWidget)

from dms_path import load_tools_dms

METHOD_PLACEHOLDER, METHOD_MEDIAN, METHOD_DMS = range(3)
DMS_ALGOS = ["PALM", "SLPAM", "PALM-eps-descent", "SLPAM-eps-descent"]
# SLPAM iterations cost more than PALM ones, so the GUI caps them lower.
MAX_ITERATIONS = {"PALM": 10, "PALM-eps-descent": 10, "SLPAM": 5, "SLPAM-eps-descent": 5}


def _combo(placeholder, items):
    box = QComboBox()
    box.addItem(placeholder)
    box.addItems(items)
    return box


def to_uint8(image):
    """Float image in [0, 1] to a contiguous uint8 array."""
    return np.ascontiguousarray(np.clip(image * 255, 0, 255).astype(np.uint8))


def to_qpixmap(image):
    """uint8 array (H, W) or (H, W, 3) to a QPixmap that owns its pixels."""
    image = np.ascontiguousarray(image)
    height, width = image.shape[:2]
    if image.ndim == 2:
        fmt, bytes_per_line = QImage.Format_Grayscale8, width
    else:
        fmt, bytes_per_line = QImage.Format_RGB888, 3 * width
    # QImage only borrows the numpy buffer: copy() so the pixmap outlives it.
    return QPixmap.fromImage(QImage(image.data, width, height, bytes_per_line, fmt).copy())


class DenoiserWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.image_noisy = None
        self.image_denoised = None

        self.method_combo_box = _combo("Select a method", ["medianBlur", "DMS"])
        self.kernel_line_edit = QLineEdit()
        self.kernel_line_edit.setPlaceholderText("Kernel size (odd integer)")
        self.edges_combo_box = _combo("Select edges similar or distinct", ["similar", "distinct"])
        self.algo_combo_box = _combo("Select an algorithm", DMS_ALGOS)
        self.length_penalization_combo_box = _combo("Select a length penalization", ["l1", "AT"])
        self.beta_DMS_line_edit = QLineEdit()
        self.beta_DMS_line_edit.setPlaceholderText("Beta")
        self.lambda_DMS_line_edit = QLineEdit()
        self.lambda_DMS_line_edit.setPlaceholderText("Lambda")
        self.dms_widgets = [self.edges_combo_box, self.algo_combo_box,
                            self.length_penalization_combo_box, self.beta_DMS_line_edit,
                            self.lambda_DMS_line_edit]

        self.load_button = QPushButton("Load image")
        self.load_button.clicked.connect(self.on_load_button_clicked)
        self.save_button = QPushButton("Save Image")
        self.save_button.clicked.connect(self.save_image)
        self.denoise_button = QPushButton("Denoise")
        self.denoise_button.clicked.connect(self.on_denoise_button_clicked)
        self.image_size_label = QLabel()
        self.denoising_time_label = QLabel()

        controls = QVBoxLayout()
        for widget in [self.method_combo_box, self.kernel_line_edit, *self.dms_widgets,
                       self.load_button, self.save_button, self.denoise_button,
                       self.image_size_label, self.denoising_time_label]:
            controls.addWidget(widget)

        # Top row: noisy | denoised. Bottom row: the two edge maps (DMS only).
        self.image_label_left, self.image_label_right = QLabel(), QLabel()
        self.image_label_left_down, self.image_label_right_down = QLabel(), QLabel()
        for left, right in [(self.image_label_left, self.image_label_right),
                            (self.image_label_left_down, self.image_label_right_down)]:
            splitter = QSplitter(Qt.Horizontal, self)
            for label in (left, right):
                label.setScaledContents(True)
                splitter.addWidget(label)
            splitter.setStretchFactor(1, 1)
            controls.addWidget(splitter)

        layout = QHBoxLayout()
        layout.addLayout(controls)
        self.setLayout(layout)

        self.method_combo_box.currentIndexChanged.connect(self.on_method_combo_box_changed)
        self.on_method_combo_box_changed(METHOD_PLACEHOLDER)

    def on_method_combo_box_changed(self, index):
        self.kernel_line_edit.setVisible(index != METHOD_DMS)
        for widget in self.dms_widgets:
            widget.setVisible(index == METHOD_DMS)

    def on_load_button_clicked(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.xpm *.jpg *.jpeg *.bmp *.tif);;All Files (*)")
        if not file_name:
            return
        image = cv2.imread(file_name, cv2.IMREAD_COLOR)
        if image is None:
            QMessageBox.warning(self, "Load image", f"Cannot read {file_name} as an image.")
            return
        self.image_noisy = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = self.image_noisy.shape[:2]
        self.image_size_label.setText(f"Image size: {width}x{height}")
        self.image_label_left.setPixmap(to_qpixmap(self.image_noisy))
        for label in (self.image_label_right, self.image_label_left_down,
                      self.image_label_right_down):
            label.clear()
        self.image_denoised = None

    def on_denoise_button_clicked(self):
        if self.image_noisy is None:
            QMessageBox.information(self, "Denoise", "Load an image first.")
            return
        start = time.time()
        try:
            method = self.method_combo_box.currentIndex()
            if method == METHOD_MEDIAN:
                denoised, edges = self.denoise_median(), None
            elif method == METHOD_DMS:
                denoised, edges = self.denoise_dms()
            else:
                raise ValueError("Select a method.")
        except ValueError as exc:
            QMessageBox.warning(self, "Denoise", str(exc))
            return

        self.image_denoised = denoised
        self.image_label_right.setPixmap(to_qpixmap(denoised))
        self.image_label_left_down.clear()
        self.image_label_right_down.clear()
        if edges is not None:
            if edges.ndim == 4:  # distinct edges: (H, W, 2, channels), show channel 0
                edges = edges[:, :, :, 0]
            self.image_label_left_down.setPixmap(to_qpixmap(to_uint8(edges[:, :, 0])))
            self.image_label_right_down.setPixmap(to_qpixmap(to_uint8(edges[:, :, 1])))
        self.denoising_time_label.setText(f"Denoising time: {time.time() - start:.2f} seconds")

    def denoise_median(self):
        try:
            ksize = int(self.kernel_line_edit.text())
        except ValueError:
            raise ValueError("Kernel size must be an integer.") from None
        if ksize < 1 or ksize % 2 == 0:
            raise ValueError("Kernel size must be a positive odd integer.")
        return cv2.medianBlur(self.image_noisy, ksize)

    def denoise_dms(self):
        edges_mode = self.edges_combo_box.currentText()
        algo = self.algo_combo_box.currentText()
        norm_type = self.length_penalization_combo_box.currentText()
        if self.edges_combo_box.currentIndex() == 0:
            raise ValueError("Select similar or distinct edges.")
        if algo not in MAX_ITERATIONS:
            raise ValueError("Select an algorithm.")
        if self.length_penalization_combo_box.currentIndex() == 0:
            raise ValueError("Select a length penalization.")
        try:
            beta = float(self.beta_DMS_line_edit.text())
            lamb = float(self.lambda_DMS_line_edit.text())
        except ValueError:
            raise ValueError("Beta and lambda must be numbers.") from None
        if beta <= 0 or lamb <= 0:
            raise ValueError("Beta and lambda must be positive.")

        tools = load_tools_dms()
        height, width = self.image_noisy.shape[:2]
        model = tools.DMS(norm_type=norm_type,
                          edges=edges_mode,
                          beta=beta,
                          lamb=lamb,
                          eps=0.2,
                          stop_criterion=1e-4,
                          MaximumIteration=MAX_ITERATIONS[algo],
                          method=algo,
                          noised_image_input=self.image_noisy.astype(np.float64) / 255.0,
                          optD="OptD",
                          dk_SLPAM_factor=1e-4,
                          eps_AT_min=0.02,
                          A=np.ones((height, width)))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            out = model.process()
        finally:
            QApplication.restoreOverrideCursor()
        return to_uint8(out[1]), out[0]

    def save_image(self):
        if self.image_denoised is None:
            QMessageBox.information(self, "Save Image", "Nothing to save yet.")
            return
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Save Image", "", "Images (*.png *.jpg *.bmp);;All Files (*)")
        if file_name and not cv2.imwrite(file_name,
                                         cv2.cvtColor(self.image_denoised, cv2.COLOR_RGB2BGR)):
            QMessageBox.warning(self, "Save Image", f"Could not write {file_name}.")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    widget = DenoiserWidget()
    widget.show()
    sys.exit(app.exec_())
