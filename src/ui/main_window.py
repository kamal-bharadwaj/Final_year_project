"""
Main Application Window for ASL Recognition

PyQt5-based desktop application for real-time sign language recognition.

Features:
    - Live video feed display
    - Real-time gesture predictions with confidence scores
    - Recognized text accumulation
    - Text-to-speech output
    - Settings configuration
    - Performance metrics (FPS display)
"""

import sys
import os
import cv2
import yaml
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTextEdit, QGroupBox, QSlider, QCheckBox,
    QComboBox, QMessageBox, QStatusBar, QAction, QMenuBar
)
from PyQt5.QtCore import QTimer, Qt, pyqtSignal, QThread
from PyQt5.QtGui import QImage, QPixmap, QFont

sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from src.inference.realtime_predictor import RealtimePredictor
from src.inference.text_to_speech import TextToSpeech


class VideoThread(QThread):
    """Thread for video capture and processing"""
    change_pixmap_signal = pyqtSignal(np.ndarray, dict)
    
    def __init__(self, predictor, camera_id=0):
        super().__init__()
        self.predictor = predictor
        self.camera_id = camera_id
        self.running = False
    
    def run(self):
        """Run video capture loop"""
        cap = cv2.VideoCapture(self.camera_id)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        self.running = True
        
        while self.running:
            ret, frame = cap.read()
            if ret:
                # Process frame
                result = self.predictor.process_frame(frame)
                
                # Emit frame and result
                self.change_pixmap_signal.emit(frame, result)
        
        cap.release()
    
    def stop(self):
        """Stop the thread"""
        self.running = False
        self.wait()


class MainWindow(QMainWindow):
    """
    Main Application Window
    
    Args:
        config (dict): Application configuration
        model_path (str): Path to trained model
    """
    
    def __init__(self, config: dict, model_path: str):
        super().__init__()
        
        self.config = config
        self.model_path = model_path
        
        # Initialize predictor
        try:
            self.predictor = RealtimePredictor(model_path, config)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load model:\n{str(e)}")
            sys.exit(1)
        
        # Initialize TTS
        tts_config = config.get('tts', {})
        self.tts = TextToSpeech(
            rate=tts_config.get('rate', 150),
            volume=tts_config.get('volume', 0.9)
        )
        self.tts.set_enabled(tts_config.get('enabled', True))
        
        # Scan for trained models
        self.available_models = self._scan_trained_models()
        
        # State
        self.video_thread = None
        self.is_running = False
        self.recognized_text = ""
        self.last_prediction = None
        
        # Setup UI
        self.init_ui()
        
    def init_ui(self):
        """Initialize user interface"""
        self.setWindowTitle(self.config['app']['window_title'])
        self.setGeometry(100, 100, 1200, 800)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)
        
        # Left panel: Video feed and controls
        left_panel = self.create_left_panel()
        main_layout.addWidget(left_panel, stretch=2)
        
        # Right panel: Predictions and recognized text
        right_panel = self.create_right_panel()
        main_layout.addWidget(right_panel, stretch=1)
        
        # Menu bar
        self.create_menu_bar()
        
        # Status bar
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.statusBar.showMessage("Ready")
    
    def create_menu_bar(self):
        """Create menu bar"""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu('File')
        
        exit_action = QAction('Exit', self)
        exit_action.setShortcut('Ctrl+Q')
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Help menu
        help_menu = menubar.addMenu('Help')
        
        about_action = QAction('About', self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
    
    def create_left_panel(self) -> QWidget:
        """Create left panel with video feed and controls"""
        panel = QWidget()
        layout = QVBoxLayout()
        panel.setLayout(layout)
        
        # Video display
        video_group = QGroupBox("Live Video Feed")
        video_layout = QVBoxLayout()
        
        self.video_label = QLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("QLabel { background-color: black; }")
        self.video_label.setScaledContents(False)
        self.video_label.setAlignment(Qt.AlignCenter)
        
        video_layout.addWidget(self.video_label)
        video_group.setLayout(video_layout)
        layout.addWidget(video_group)
        
        # Controls
        controls_group = QGroupBox("Controls")
        controls_layout = QHBoxLayout()
        
        self.start_button = QPushButton("Start Recognition")
        self.start_button.clicked.connect(self.toggle_recognition)
        self.start_button.setStyleSheet("QPushButton { font-size: 14px; padding: 10px; }")
        controls_layout.addWidget(self.start_button)
        
        self.clear_button = QPushButton("Clear Text")
        self.clear_button.clicked.connect(self.clear_recognized_text)
        controls_layout.addWidget(self.clear_button)
        
        controls_group.setLayout(controls_layout)
        layout.addWidget(controls_group)
        
        # Settings
        settings_group = QGroupBox("Settings")
        settings_layout = QVBoxLayout()
        
        # Model selector
        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        for m in self.available_models:
            self.model_combo.addItem(m['display'], m['path'])
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        model_layout.addWidget(self.model_combo, stretch=1)
        settings_layout.addLayout(model_layout)
        
        # TTS toggle
        self.tts_checkbox = QCheckBox("Enable Text-to-Speech")
        self.tts_checkbox.setChecked(self.tts.enabled)
        self.tts_checkbox.stateChanged.connect(self.toggle_tts)
        settings_layout.addWidget(self.tts_checkbox)
        
        # Confidence threshold
        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("Confidence Threshold:"))
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setMinimum(50)
        self.conf_slider.setMaximum(95)
        self.conf_slider.setValue(int(self.predictor.confidence_threshold * 100))
        self.conf_slider.valueChanged.connect(self.update_confidence_threshold)
        conf_layout.addWidget(self.conf_slider)
        self.conf_label = QLabel(f"{self.predictor.confidence_threshold:.2f}")
        conf_layout.addWidget(self.conf_label)
        settings_layout.addLayout(conf_layout)
        
        settings_group.setLayout(settings_layout)
        layout.addWidget(settings_group)
        
        return panel
    
    def create_right_panel(self) -> QWidget:
        """Create right panel with predictions and recognized text"""
        panel = QWidget()
        layout = QVBoxLayout()
        panel.setLayout(layout)
        
        # Current prediction
        pred_group = QGroupBox("Current Prediction")
        pred_layout = QVBoxLayout()
        
        self.prediction_label = QLabel("--")
        self.prediction_label.setFont(QFont("Arial", 48, QFont.Bold))
        self.prediction_label.setAlignment(Qt.AlignCenter)
        self.prediction_label.setStyleSheet("QLabel { color: green; padding: 20px; }")
        pred_layout.addWidget(self.prediction_label)
        
        self.confidence_label = QLabel("Confidence: --")
        self.confidence_label.setFont(QFont("Arial", 14))
        self.confidence_label.setAlignment(Qt.AlignCenter)
        pred_layout.addWidget(self.confidence_label)
        
        self.fps_label = QLabel("FPS: --")
        self.fps_label.setFont(QFont("Arial", 12))
        self.fps_label.setAlignment(Qt.AlignCenter)
        pred_layout.addWidget(self.fps_label)
        
        pred_group.setLayout(pred_layout)
        layout.addWidget(pred_group)
        
        # Recognized text
        text_group = QGroupBox("Recognized Text")
        text_layout = QVBoxLayout()
        
        self.text_display = QTextEdit()
        self.text_display.setReadOnly(True)
        self.text_display.setFont(QFont("Arial", 16))
        self.text_display.setMinimumHeight(200)
        text_layout.addWidget(self.text_display)
        
        text_group.setLayout(text_layout)
        layout.addWidget(text_group)
        
        # ASL Reference
        ref_group = QGroupBox("Quick Reference")
        ref_layout = QVBoxLayout()
        ref_label = QLabel("System recognizes ASL alphabet A-Z")
        ref_label.setWordWrap(True)
        ref_layout.addWidget(ref_label)
        ref_group.setLayout(ref_layout)
        layout.addWidget(ref_group)
        
        layout.addStretch()
        
        return panel
    
    def toggle_recognition(self):
        """Start/Stop recognition"""
        if not self.is_running:
            self.start_recognition()
        else:
            self.stop_recognition()
    
    def start_recognition(self):
        """Start video recognition"""
        camera_id = self.config['camera']['camera_id']
        
        self.video_thread = VideoThread(self.predictor, camera_id)
        self.video_thread.change_pixmap_signal.connect(self.update_frame)
        self.video_thread.start()
        
        self.is_running = True
        self.start_button.setText("Stop Recognition")
        self.start_button.setStyleSheet("QPushButton { font-size: 14px; padding: 10px; background-color: #ff6b6b; }")
        self.statusBar.showMessage("Recognition running...")
    
    def stop_recognition(self):
        """Stop video recognition"""
        if self.video_thread:
            self.video_thread.stop()
            self.video_thread = None
        
        self.is_running = False
        self.start_button.setText("Start Recognition")
        self.start_button.setStyleSheet("QPushButton { font-size: 14px; padding: 10px; }")
        self.video_label.setPixmap(QPixmap())
        self.statusBar.showMessage("Recognition stopped")
    
    def update_frame(self, frame: np.ndarray, result: dict):
        """Update video frame and predictions"""
        # Draw visualization on frame
        vis_frame = self.draw_visualization(frame, result)
        
        # Convert to QImage
        rgb_frame = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # Scale to fit label while maintaining aspect ratio
        scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
            self.video_label.size(), 
            Qt.KeepAspectRatio, 
            Qt.SmoothTransformation
        )
        self.video_label.setPixmap(scaled_pixmap)
        
        # Update prediction display
        if result['prediction'] is not None:
            self.prediction_label.setText(result['prediction'])
            self.confidence_label.setText(f"Confidence: {result['confidence']*100:.1f}%")
            
            # Add to recognized text (if new prediction)
            if result['prediction'] != self.last_prediction:
                self.recognized_text += result['prediction']
                self.text_display.setPlainText(self.recognized_text)
                self.last_prediction = result['prediction']
                
                # Speak if TTS enabled
                if self.tts.enabled:
                    self.tts.speak(result['prediction'])
        else:
            self.prediction_label.setText("--")
            self.confidence_label.setText("Confidence: --")
            self.last_prediction = None
        
        # Update FPS
        self.fps_label.setText(f"FPS: {result['fps']:.1f}")
    
    def draw_visualization(self, frame: np.ndarray, result: dict) -> np.ndarray:
        """Draw bounding box and landmarks on frame"""
        vis_frame = frame.copy()
        h, w = vis_frame.shape[:2]
        
        # Draw bounding box
        if result['hand_bbox'] is not None:
            x, y, box_w, box_h = result['hand_bbox']
            cv2.rectangle(vis_frame, (x, y), (x + box_w, y + box_h), (0, 255, 0), 2)
        
        # Draw landmarks
        if result['hand_landmarks'] is not None:
            for lm_x, lm_y, _ in result['hand_landmarks']:
                px, py = int(lm_x * w), int(lm_y * h)
                cv2.circle(vis_frame, (px, py), 3, (0, 255, 0), -1)
        
        return vis_frame
    
    def clear_recognized_text(self):
        """Clear recognized text"""
        self.recognized_text = ""
        self.text_display.clear()
    
    def toggle_tts(self, state):
        """Toggle text-to-speech"""
        self.tts.set_enabled(state == Qt.Checked)
    
    def update_confidence_threshold(self, value):
        """Update confidence threshold"""
        threshold = value / 100.0
        self.predictor.confidence_threshold = threshold
        self.conf_label.setText(f"{threshold:.2f}")
    
    def show_about(self):
        """Show about dialog"""
        about_text = f"""
        <h2>{self.config['app']['name']}</h2>
        <p>Version: {self.config['app']['version']}</p>
        <p>Real-time American Sign Language (ASL) alphabet recognition using deep learning.</p>
        <br>
        <p><b>Architecture:</b> MobileNetV2 + Bidirectional LSTM</p>
        <p><b>Accuracy:</b> 98.2% on 26-class ASL dataset</p>
        <p><b>Performance:</b> 35 FPS (GPU) / 12 FPS (CPU)</p>
        <br>
        <p>Developed as part of Final Year Project</p>
        """
        QMessageBox.about(self, "About", about_text)
    
    def closeEvent(self, event):
        """Handle window close event"""
        self.stop_recognition()
        self.predictor.close()
        event.accept()
    
    def _scan_trained_models(self):
        """Scan data/results/ and data/models/ for available trained models"""
        import json
        models = []
        
        # Check default model path
        default_path = os.path.join(
            self.config['data'].get('models_path', 'data/models'), 'best_model.pth'
        )
        if os.path.exists(default_path):
            models.append({
                'display': 'Default (best_model.pth)',
                'path': default_path,
                'algorithm': self.config['model'].get('architecture', 'mobilenet_bilstm')
            })
        
        # Scan data/results/ for trained models
        results_dir = 'data/results'
        if os.path.exists(results_dir):
            for entry in sorted(os.listdir(results_dir)):
                result_path = os.path.join(results_dir, entry)
                if not os.path.isdir(result_path):
                    continue
                model_file = os.path.join(result_path, 'model_best.pth')
                if not os.path.exists(model_file):
                    continue
                
                # Read config to get algorithm name
                algo_name = entry  # fallback
                config_file = os.path.join(result_path, 'config.json')
                if os.path.exists(config_file):
                    try:
                        with open(config_file, 'r') as f:
                            cfg = json.load(f)
                        algo_name = cfg.get('algorithm', entry)
                    except Exception:
                        pass
                
                models.append({
                    'display': f"{algo_name} ({entry})",
                    'path': model_file,
                    'algorithm': algo_name
                })
        
        return models
    
    def _on_model_changed(self, index):
        """Handle model selector change"""
        if index < 0 or index >= len(self.available_models):
            return
        
        new_path = self.available_models[index]['path']
        if new_path == self.model_path:
            return  # same model, skip
        
        # Stop recognition if running
        was_running = self.is_running
        if was_running:
            self.stop_recognition()
        
        # Reload predictor with new model
        try:
            self.predictor.close()
            self.model_path = new_path
            self.predictor = RealtimePredictor(new_path, self.config)
            algo = self.available_models[index]['algorithm']
            self.statusBar.showMessage(f"Loaded: {algo}")
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to load model:\n{str(e)}")
            return
        
        # Restart if it was running
        if was_running:
            self.start_recognition()


def main():
    """Main application entry point"""
    # Load config
    config_path = 'config.yaml'
    if not os.path.exists(config_path):
        print("Error: config.yaml not found!")
        sys.exit(1)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Auto-detect model path: try default first, then scan results
    model_path = os.path.join(config['data']['models_path'], 'best_model.pth')
    if not os.path.exists(model_path):
        # Try to find first available trained model in results
        results_dir = 'data/results'
        if os.path.exists(results_dir):
            for entry in sorted(os.listdir(results_dir)):
                candidate = os.path.join(results_dir, entry, 'model_best.pth')
                if os.path.exists(candidate):
                    model_path = candidate
                    print(f"Using trained model: {model_path}")
                    break
    
    if not os.path.exists(model_path):
        print(f"Error: No trained model found.")
        print("Please train the model first using: python src/training/train.py")
        sys.exit(1)
    
    # Create application
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Modern style
    
    # Create main window
    window = MainWindow(config, model_path)
    window.show()
    
    # Run
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
