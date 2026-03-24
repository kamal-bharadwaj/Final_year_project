"""
Dynamic Comparison Report Generator

Generates visual comparison charts for any 2+ selected training runs.
Supports bar charts, radar charts, heatmaps, and training curve overlays.
"""

import os
import json
import numpy as np
from pathlib import Path
from datetime import datetime

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


class ComparisonReport:
    """
    Generate comparison reports for multiple training runs.
    
    Args:
        results_dirs: List of result directory paths to compare
        output_dir: Where to save comparison charts
    """
    
    def __init__(self, results_dirs, output_dir=None):
        self.results = []
        self.output_dir = output_dir or os.path.join('data', 'comparison_reports',
                                                      datetime.now().strftime('%Y%m%d_%H%M%S'))
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Load all results
        for rdir in results_dirs:
            result = self._load_result(rdir)
            if result:
                self.results.append(result)
    
    def _load_result(self, results_dir):
        """Load training results from a directory"""
        try:
            log_path = os.path.join(results_dir, 'training_log.json')
            config_path = os.path.join(results_dir, 'config.json')
            
            with open(log_path, 'r') as f:
                log_data = json.load(f)
            
            config_data = {}
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config_data = json.load(f)
            
            return {
                'dir': results_dir,
                'algorithm': log_data.get('algorithm', 'unknown'),
                'best_val_acc': log_data.get('best_val_acc', 0),
                'best_epoch': log_data.get('best_epoch', 0),
                'total_epochs': log_data.get('total_epochs_run', 0),
                'history': log_data.get('history', {}),
                'config': config_data.get('config', {}),
                'completed_at': log_data.get('completed_at', '')
            }
        except Exception as e:
            print(f"⚠ Could not load results from {results_dir}: {e}")
            return None
    
    def generate_all(self):
        """Generate all comparison charts"""
        if not HAS_MATPLOTLIB:
            print("⚠ matplotlib not installed. Cannot generate visual reports.")
            return None
        
        if len(self.results) < 2:
            print("⚠ Need at least 2 results to compare.")
            return None
        
        charts = []
        charts.append(self.plot_accuracy_comparison())
        charts.append(self.plot_training_curves())
        charts.append(self.plot_model_summary_table())
        
        # Generate summary
        summary = self._generate_summary()
        summary_path = os.path.join(self.output_dir, 'comparison_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n📊 Comparison report saved to: {self.output_dir}")
        return self.output_dir
    
    def plot_accuracy_comparison(self):
        """Bar chart comparing best validation accuracy across algorithms"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        names = [r['algorithm'] for r in self.results]
        accuracies = [r['best_val_acc'] for r in self.results]
        
        # Color coding by accuracy
        colors = []
        for acc in accuracies:
            if acc >= 95:
                colors.append('#22c55e')  # Green
            elif acc >= 85:
                colors.append('#3b82f6')  # Blue
            elif acc >= 75:
                colors.append('#f59e0b')  # Amber
            else:
                colors.append('#ef4444')  # Red
        
        bars = ax.bar(names, accuracies, color=colors, edgecolor='white', linewidth=1.5)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                    f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        ax.set_ylabel('Best Validation Accuracy (%)', fontsize=12)
        ax.set_title('Algorithm Accuracy Comparison', fontsize=14, fontweight='bold')
        ax.set_ylim(0, max(accuracies) * 1.12)
        ax.grid(axis='y', alpha=0.3)
        
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout()
        
        path = os.path.join(self.output_dir, 'accuracy_comparison.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        return path
    
    def plot_training_curves(self):
        """Overlay training curves for all algorithms"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.results)))
        
        for i, result in enumerate(self.results):
            history = result['history']
            label = result['algorithm']
            color = colors[i]
            
            epochs = range(1, len(history.get('train_loss', [])) + 1)
            
            # Loss curves
            if 'train_loss' in history:
                axes[0].plot(epochs, history['train_loss'], 
                           color=color, linestyle='--', alpha=0.5)
            if 'val_loss' in history:
                axes[0].plot(epochs, history['val_loss'],
                           color=color, label=label, linewidth=2)
            
            # Accuracy curves
            if 'train_acc' in history:
                axes[1].plot(epochs, history['train_acc'],
                           color=color, linestyle='--', alpha=0.5)
            if 'val_acc' in history:
                axes[1].plot(epochs, history['val_acc'],
                           color=color, label=label, linewidth=2)
        
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Validation Loss', fontweight='bold')
        axes[0].legend(loc='upper right', fontsize=8)
        axes[0].grid(alpha=0.3)
        
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Validation Accuracy', fontweight='bold')
        axes[1].legend(loc='lower right', fontsize=8)
        axes[1].grid(alpha=0.3)
        
        plt.suptitle('Training Curves Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        path = os.path.join(self.output_dir, 'training_curves.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        return path
    
    def plot_model_summary_table(self):
        """Create a summary table as an image"""
        fig, ax = plt.subplots(figsize=(12, max(3, len(self.results) * 0.8 + 1)))
        ax.axis('off')
        
        # Table data
        headers = ['Algorithm', 'Best Acc (%)', 'Best Epoch', 'Total Epochs', 'Rank']
        
        # Sort by accuracy for ranking
        sorted_results = sorted(self.results, key=lambda x: x['best_val_acc'], reverse=True)
        
        rows = []
        for rank, r in enumerate(sorted_results, 1):
            medal = ['🥇', '🥈', '🥉'][rank-1] if rank <= 3 else f'#{rank}'
            rows.append([
                r['algorithm'],
                f"{r['best_val_acc']:.2f}",
                str(r['best_epoch']),
                str(r['total_epochs']),
                medal
            ])
        
        table = ax.table(
            cellText=rows, colLabels=headers,
            cellLoc='center', loc='center',
            colColours=['#e2e8f0'] * len(headers)
        )
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 1.5)
        
        # Style header
        for j in range(len(headers)):
            table[0, j].set_text_props(fontweight='bold')
        
        plt.title('Algorithm Performance Summary', fontsize=14, fontweight='bold', pad=20)
        
        path = os.path.join(self.output_dir, 'summary_table.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        return path
    
    def _generate_summary(self):
        """Generate JSON summary of comparison"""
        sorted_results = sorted(
            self.results, key=lambda x: x['best_val_acc'], reverse=True
        )
        
        return {
            'comparison_date': datetime.now().isoformat(),
            'num_algorithms': len(self.results),
            'ranking': [
                {
                    'rank': i + 1,
                    'algorithm': r['algorithm'],
                    'best_val_acc': r['best_val_acc'],
                    'best_epoch': r['best_epoch'],
                    'total_epochs': r['total_epochs']
                }
                for i, r in enumerate(sorted_results)
            ],
            'best_algorithm': sorted_results[0]['algorithm'] if sorted_results else None,
            'best_accuracy': sorted_results[0]['best_val_acc'] if sorted_results else 0
        }


def get_available_results(results_base_dir='data/results'):
    """
    Scan data/results/ for available training runs.
    
    Returns:
        List of dicts with 'dir', 'algorithm', 'timestamp' for each run
    """
    available = []
    base = Path(results_base_dir)
    
    if not base.exists():
        return available
    
    for subdir in sorted(base.iterdir()):
        if subdir.is_dir():
            log_path = subdir / 'training_log.json'
            if log_path.exists():
                try:
                    with open(log_path) as f:
                        data = json.load(f)
                    available.append({
                        'dir': str(subdir),
                        'algorithm': data.get('algorithm', 'unknown'),
                        'best_acc': data.get('best_val_acc', 0),
                        'epochs': data.get('total_epochs_run', 0),
                        'completed': data.get('completed_at', 'N/A')
                    })
                except Exception:
                    pass
    
    return available
