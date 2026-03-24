"""
Comparison Dialog - Select and compare training results

Allows users to select any 2+ training runs from saved results
and generate visual comparison reports (charts, tables, rankings).
"""

import os
import sys
import json
from pathlib import Path

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QListWidget, QListWidgetItem, QMessageBox, QGroupBox,
    QTextEdit, QProgressBar, QSplitter, QApplication
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.training.comparison_report import ComparisonReport, get_available_results


DIALOG_STYLE = """
QDialog {
    background-color: #0f172a;
}
QGroupBox {
    font-weight: bold;
    font-size: 13px;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 20px;
    background-color: #1e293b;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QLabel {
    color: #cbd5e1;
    font-size: 12px;
}
QListWidget {
    background-color: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 6px;
    font-size: 12px;
    padding: 4px;
}
QListWidget::item {
    padding: 8px;
    border-bottom: 1px solid #334155;
    border-radius: 4px;
    margin: 2px;
}
QListWidget::item:selected {
    background-color: #3b82f6;
    color: white;
}
QListWidget::item:hover {
    background-color: #334155;
}
QPushButton {
    font-size: 12px;
    font-weight: bold;
    border-radius: 6px;
    padding: 8px 16px;
    min-height: 32px;
}
QPushButton#generateBtn {
    background-color: #8b5cf6;
    color: white;
    border: none;
    font-size: 13px;
}
QPushButton#generateBtn:hover {
    background-color: #7c3aed;
}
QPushButton#generateBtn:disabled {
    background-color: #4b5563;
    color: #9ca3af;
}
QPushButton#refreshBtn {
    background-color: #334155;
    color: #e2e8f0;
    border: 1px solid #475569;
}
QPushButton#refreshBtn:hover {
    background-color: #475569;
}
QPushButton#selectAllBtn {
    background-color: #334155;
    color: #e2e8f0;
    border: 1px solid #475569;
}
QPushButton#openBtn {
    background-color: #22c55e;
    color: white;
    border: none;
}
QPushButton#openBtn:hover {
    background-color: #16a34a;
}
QTextEdit {
    background-color: #1e293b;
    color: #94a3b8;
    border: 1px solid #334155;
    border-radius: 6px;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 11px;
    padding: 8px;
}
"""


class ComparisonDialog(QDialog):
    """
    Dialog for selecting training runs and generating comparison reports.
    
    Users can check any 2+ saved training runs and click Generate
    to produce comparison charts and rankings.
    """
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("📊 Algorithm Comparison")
        self.setMinimumSize(700, 550)
        self.setStyleSheet(DIALOG_STYLE)
        
        self.results_dir = None
        self._build_ui()
        self._load_results()
    
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(12, 8, 12, 8)
        
        # Title
        title = QLabel("📊 Compare Training Results")
        title.setFont(QFont("Segoe UI", 14, QFont.Bold))
        title.setStyleSheet("color: #f1f5f9;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Info
        info = QLabel("Select 2 or more training runs to compare. "
                      "Check the boxes next to the runs you want to include.")
        info.setStyleSheet("color: #94a3b8; font-size: 11px;")
        info.setAlignment(Qt.AlignCenter)
        info.setWordWrap(True)
        layout.addWidget(info)
        
        # Main content
        splitter = QSplitter(Qt.Horizontal)
        
        # Left: Results list
        list_group = QGroupBox("🗂️ Saved Training Runs")
        list_layout = QVBoxLayout(list_group)
        
        self.results_list = QListWidget()
        self.results_list.setSelectionMode(QListWidget.MultiSelection)
        list_layout.addWidget(self.results_list)
        
        # List buttons
        list_btn_layout = QHBoxLayout()
        
        self.select_all_btn = QPushButton("Select All")
        self.select_all_btn.setObjectName("selectAllBtn")
        self.select_all_btn.clicked.connect(self._select_all)
        list_btn_layout.addWidget(self.select_all_btn)
        
        self.refresh_btn = QPushButton("🔄 Refresh")
        self.refresh_btn.setObjectName("refreshBtn")
        self.refresh_btn.clicked.connect(self._load_results)
        list_btn_layout.addWidget(self.refresh_btn)
        
        list_layout.addLayout(list_btn_layout)
        splitter.addWidget(list_group)
        
        # Right: Details and actions
        right_widget = QGroupBox("📋 Details")
        right_layout = QVBoxLayout(right_widget)
        
        self.details_text = QTextEdit()
        self.details_text.setReadOnly(True)
        self.details_text.setMaximumHeight(200)
        self.details_text.setText("Select runs from the list to see details...")
        right_layout.addWidget(self.details_text)
        
        # Selected count
        self.selected_label = QLabel("Selected: 0 runs")
        self.selected_label.setStyleSheet("color: #fbbf24; font-size: 13px; font-weight: bold;")
        self.selected_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.selected_label)
        
        # Generate button
        self.generate_btn = QPushButton("📊  Generate Comparison Report")
        self.generate_btn.setObjectName("generateBtn")
        self.generate_btn.clicked.connect(self._generate_report)
        right_layout.addWidget(self.generate_btn)
        
        # Open results button
        self.open_btn = QPushButton("📂  Open Results Folder")
        self.open_btn.setObjectName("openBtn")
        self.open_btn.clicked.connect(self._open_results)
        self.open_btn.setEnabled(False)
        right_layout.addWidget(self.open_btn)
        
        right_layout.addStretch()
        splitter.addWidget(right_widget)
        
        splitter.setSizes([400, 300])
        layout.addWidget(splitter)
        
        # Connect selection change
        self.results_list.itemSelectionChanged.connect(self._on_selection_changed)
    
    def _load_results(self):
        """Load available training results"""
        self.results_list.clear()
        
        results = get_available_results()
        
        if not results:
            item = QListWidgetItem("No training results found yet.")
            item.setFlags(item.flags() & ~Qt.ItemIsSelectable)
            self.results_list.addItem(item)
            self.details_text.setText(
                "No training results found.\n\n"
                "Train a model using the Training Dashboard first,\n"
                "then come back here to compare results."
            )
            return
        
        for r in results:
            label = (
                f"🧠 {r['algorithm']}  |  "
                f"Acc: {r['best_acc']:.1f}%  |  "
                f"Epochs: {r['epochs']}  |  "
                f"{r['completed'][:10] if r['completed'] != 'N/A' else 'N/A'}"
            )
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, r['dir'])
            item.setData(Qt.UserRole + 1, r)
            self.results_list.addItem(item)
        
        self._update_selected_count()
    
    def _on_selection_changed(self):
        """Update details when selection changes"""
        selected = self.results_list.selectedItems()
        self._update_selected_count()
        
        if not selected:
            self.details_text.setText("Select runs to see details...")
            return
        
        text = ""
        for item in selected:
            data = item.data(Qt.UserRole + 1)
            if data:
                text += f"━━━ {data['algorithm']} ━━━\n"
                text += f"  Best Accuracy: {data['best_acc']:.2f}%\n"
                text += f"  Epochs Run:    {data['epochs']}\n"
                text += f"  Completed:     {data['completed']}\n"
                text += f"  Path:          {data['dir']}\n\n"
        
        self.details_text.setText(text)
    
    def _update_selected_count(self):
        count = len(self.results_list.selectedItems())
        self.selected_label.setText(f"Selected: {count} runs")
        
        if count >= 2:
            self.selected_label.setStyleSheet(
                "color: #22c55e; font-size: 13px; font-weight: bold;"
            )
        else:
            self.selected_label.setStyleSheet(
                "color: #fbbf24; font-size: 13px; font-weight: bold;"
            )
    
    def _select_all(self):
        """Select all items"""
        self.results_list.selectAll()
    
    def _generate_report(self):
        """Generate comparison report for selected runs"""
        selected = self.results_list.selectedItems()
        
        if len(selected) < 2:
            QMessageBox.warning(self, "Selection Required",
                "Please select at least 2 training runs to compare.")
            return
        
        # Get directories
        dirs = []
        for item in selected:
            dir_path = item.data(Qt.UserRole)
            if dir_path:
                dirs.append(dir_path)
        
        if len(dirs) < 2:
            QMessageBox.warning(self, "Error", "Could not read selected results.")
            return
        
        # Generate report
        try:
            self.generate_btn.setEnabled(False)
            self.generate_btn.setText("⏳ Generating...")
            QApplication.processEvents()
            
            report = ComparisonReport(dirs)
            output_dir = report.generate_all()
            
            if output_dir:
                self.results_dir = output_dir
                self.open_btn.setEnabled(True)
                
                QMessageBox.information(self, "Report Generated",
                    f"📊 Comparison report generated!\n\n"
                    f"Charts saved to:\n{output_dir}\n\n"
                    f"Files:\n"
                    f"  • accuracy_comparison.png\n"
                    f"  • training_curves.png\n"
                    f"  • summary_table.png\n"
                    f"  • comparison_summary.json")
            else:
                QMessageBox.warning(self, "Warning",
                    "Report generation returned no output.\n"
                    "Make sure matplotlib is installed.")
        except Exception as e:
            QMessageBox.critical(self, "Error",
                f"Failed to generate report:\n\n{str(e)}")
        finally:
            self.generate_btn.setEnabled(True)
            self.generate_btn.setText("📊  Generate Comparison Report")
    
    def _open_results(self):
        """Open results folder in file explorer"""
        if self.results_dir and os.path.isdir(self.results_dir):
            os.startfile(self.results_dir)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    dialog = ComparisonDialog()
    dialog.show()
    sys.exit(app.exec_())
