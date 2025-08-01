import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.metrics import classification_report
import tensorflow as tf
from federated_trainer import FederatedLearningTrainer
from dp_lime_explainer import DifferentiallyPrivateLIME
from federated_data_utils import FederatedDataPartitioner
import federated_config as fconfig
import config

class EvaluationFramework:
    """
    Comprehensive evaluation framework for comparing centralized, FL, and FL-DPX models
    """
    
    def __init__(self):
        self.results = {
            'centralized': {},
            'fl_standard': {},
            'fl_dpx': {}
        }
        self.evaluation_data = None
        
    def load_centralized_model(self, model_path=None):
        """Load the centralized baseline model"""
        if model_path is None:
            model_path = os.path.join(config.CNN_MODEL_PATH, config.BEST_MODEL_FILE)
        
        if os.path.exists(model_path):
            return tf.keras.models.load_model(model_path)
        else:
            # Fallback to pickle model
            model_path = os.path.join(config.CNN_MODEL_PATH, config.MODEL_FILE)
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    return pickle.load(f)
            else:
                raise FileNotFoundError("Centralized model not found")
    
    def load_fl_standard_model(self, model_path=None):
        """Load the standard federated learning model"""
        if model_path is None:
            model_path = os.path.join(fconfig.FEDERATED_MODEL_PATH, 'fl_standard_model.h5')
        
        if os.path.exists(model_path):
            return tf.keras.models.load_model(model_path)
        else:
            raise FileNotFoundError("FL standard model not found")
    
    def load_fl_dpx_model(self, model_path=None):
        """Load the FL-DPX model (same as FL standard, but used with DP explanations)"""
        return self.load_fl_standard_model(model_path)
    
    def prepare_evaluation_data(self):
        """Prepare unified test data for evaluation"""
        print("[INFO] Preparing evaluation data...")
        
        # Use federated data partitioner to get global test data
        partitioner = FederatedDataPartitioner()
        
        # Check if federated data exists
        client_data_path = os.path.join(fconfig.CLIENT_DATA_PATH, 'client_0.pkl')
        if not os.path.exists(client_data_path):
            print("[INFO] Creating federated data...")
            partitioner.create_federated_data()
        
        # Load test data from first client (all have same test set in IID)
        global_test = partitioner.get_global_test_data()
        
        # Load label binarizer
        label_path = os.path.join(fconfig.FEDERATED_MODEL_PATH, 'federated_label_transform.pkl')
        if os.path.exists(label_path):
            with open(label_path, 'rb') as f:
                label_binarizer = pickle.load(f)
        else:
            label_binarizer = pickle.load(open(config.LABEL_TRANSFORM_FILE, 'rb'))
        
        self.evaluation_data = {
            'x_test': global_test['x_test'],
            'y_test': global_test['y_test'],
            'classes': label_binarizer.classes_,
            'label_binarizer': label_binarizer
        }
        
        print(f"[INFO] Evaluation data prepared: {len(global_test['x_test'])} test samples")
        return self.evaluation_data
    
    def evaluate_model_performance(self, model, model_name):
        """Evaluate model performance metrics"""
        if self.evaluation_data is None:
            self.prepare_evaluation_data()
        
        print(f"[INFO] Evaluating {model_name} performance...")
        
        # Get predictions
        x_test = self.evaluation_data['x_test']
        y_test = self.evaluation_data['y_test']
        y_true = np.argmax(y_test, axis=1)
        
        # Model predictions
        y_pred_probs = model.predict(x_test)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted'
        )
        
        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
            y_true, y_pred, average=None
        )
        
        # Store results
        self.results[model_name]['performance'] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'y_true': y_true,
            'y_pred': y_pred,
            'y_pred_probs': y_pred_probs
        }
        
        print(f"[INFO] {model_name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        return self.results[model_name]['performance']
    
    def evaluate_explanation_quality(self, model, model_name, num_samples=50):
        """Evaluate explanation quality for FL-DPX"""
        if model_name != 'fl_dpx':
            print(f"[INFO] Explanation quality evaluation only for FL-DPX, skipping {model_name}")
            return None
        
        if self.evaluation_data is None:
            self.prepare_evaluation_data()
        
        print("[INFO] Evaluating explanation quality for FL-DPX...")
        
        # Sample test images
        x_test = self.evaluation_data['x_test']
        sample_indices = np.random.choice(len(x_test), min(num_samples, len(x_test)), replace=False)
        
        explanation_results = {}
        
        for epsilon in fconfig.EPSILON_VALUES:
            print(f"[INFO] Testing epsilon = {epsilon}")
            
            dp_explainer = DifferentiallyPrivateLIME(epsilon=epsilon)
            
            epsilon_results = []
            for idx in sample_indices:
                image = x_test[idx]
                
                # Generate DP explanation
                dp_result = dp_explainer.explain_with_dp(model, image)
                
                # Compare explanations
                comparison = dp_explainer.compare_explanations(dp_result)
                epsilon_results.append(comparison)
            
            # Average across samples
            avg_metrics = {
                metric: np.mean([r[metric] for r in epsilon_results])
                for metric in epsilon_results[0].keys()
            }
            
            explanation_results[epsilon] = avg_metrics
        
        self.results[model_name]['explanation_quality'] = explanation_results
        return explanation_results
    
    def run_comprehensive_evaluation(self):
        """Run comprehensive evaluation of all three models"""
        print("[INFO] Starting comprehensive evaluation...")
        
        # Prepare evaluation data
        self.prepare_evaluation_data()
        
        # Evaluate Centralized Model
        print("\n[=== Evaluating Centralized Model ===]")
        try:
            centralized_model = self.load_centralized_model()
            self.evaluate_model_performance(centralized_model, 'centralized')
        except FileNotFoundError as e:
            print(f"[WARNING] Centralized model not found: {e}")
            print("[INFO] Please run train.py first to create centralized baseline")
        
        # Evaluate Standard FL Model
        print("\n[=== Evaluating Standard FL Model ===]")
        try:
            fl_standard_model = self.load_fl_standard_model()
            self.evaluate_model_performance(fl_standard_model, 'fl_standard')
        except FileNotFoundError as e:
            print(f"[WARNING] FL standard model not found: {e}")
            print("[INFO] Please run federated_trainer.py first to create FL model")
        
        # Evaluate FL-DPX Model
        print("\n[=== Evaluating FL-DPX Model ===]")
        try:
            fl_dpx_model = self.load_fl_dpx_model()
            self.evaluate_model_performance(fl_dpx_model, 'fl_dpx')
            self.evaluate_explanation_quality(fl_dpx_model, 'fl_dpx')
        except FileNotFoundError as e:
            print(f"[WARNING] FL-DPX model not found: {e}")
            print("[INFO] Please run federated_trainer.py first to create FL model")
        
        # Save results
        self.save_evaluation_results()
        
        return self.results
    
    def generate_comparison_plots(self):
        """Generate comprehensive comparison plots"""
        print("[INFO] Generating comparison plots...")
        
        # Create results directory
        os.makedirs(fconfig.FL_RESULTS_PATH, exist_ok=True)
        
        # 1. Model Performance Comparison
        self._plot_model_performance()
        
        # 2. Privacy-Utility Tradeoff
        if 'fl_dpx' in self.results and 'explanation_quality' in self.results['fl_dpx']:
            self._plot_privacy_utility_tradeoff()
        
        # 3. Per-class Performance
        self._plot_per_class_performance()
        
        # 4. Confusion Matrices
        self._plot_confusion_matrices()
        
        print(f"[INFO] Comparison plots saved to {fconfig.FL_RESULTS_PATH}")
    
    def _plot_model_performance(self):
        """Plot model performance comparison"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        models = []
        accuracies = []
        f1_scores = []
        
        for model_name in ['centralized', 'fl_standard', 'fl_dpx']:
            if model_name in self.results and 'performance' in self.results[model_name]:
                models.append(model_name.upper())
                accuracies.append(self.results[model_name]['performance']['accuracy'])
                f1_scores.append(self.results[model_name]['performance']['f1_score'])
        
        if models:
            x = np.arange(len(models))
            width = 0.35
            
            bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8)
            bars2 = ax.bar(x + width/2, f1_scores, width, label='F1-Score', alpha=0.8)
            
            ax.set_xlabel('Model Type')
            ax.set_ylabel('Score')
            ax.set_title('Model Performance Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(models)
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax.annotate(f'{height:.3f}',
                              xy=(bar.get_x() + bar.get_width() / 2, height),
                              xytext=(0, 3),
                              textcoords="offset points",
                              ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(os.path.join(fconfig.FL_RESULTS_PATH, 'model_performance.png'), dpi=300)
            plt.close()
    
    def _plot_privacy_utility_tradeoff(self):
        """Plot privacy-utility tradeoff for FL-DPX"""
        if 'fl_dpx' not in self.results or 'explanation_quality' not in self.results['fl_dpx']:
            return
        
        explanation_data = self.results['fl_dpx']['explanation_quality']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Privacy-Utility Tradeoff Analysis (FL-DPX)', fontsize=16)
        
        epsilons = sorted(explanation_data.keys())
        
        # Feature Agreement
        feature_agreements = [explanation_data[eps]['feature_agreement'] for eps in epsilons]
        axes[0, 0].plot(epsilons, feature_agreements, 'bo-', linewidth=2, markersize=8)
        axes[0, 0].set_xlabel('Privacy Budget (ε)')
        axes[0, 0].set_ylabel('Feature Agreement')
        axes[0, 0].set_title('Top-K Feature Agreement')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_xscale('log')
        
        # Rank Correlation
        kendall_taus = [explanation_data[eps]['kendall_tau'] for eps in epsilons]
        axes[0, 1].plot(epsilons, kendall_taus, 'ro-', linewidth=2, markersize=8)
        axes[0, 1].set_xlabel('Privacy Budget (ε)')
        axes[0, 1].set_ylabel('Kendall\'s Tau')
        axes[0, 1].set_title('Rank Correlation (Kendall\'s Tau)')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_xscale('log')
        
        # MAE
        maes = [explanation_data[eps]['mean_absolute_error'] for eps in epsilons]
        axes[1, 0].plot(epsilons, maes, 'go-', linewidth=2, markersize=8)
        axes[1, 0].set_xlabel('Privacy Budget (ε)')
        axes[1, 0].set_ylabel('Mean Absolute Error')
        axes[1, 0].set_title('Explanation Fidelity (MAE)')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_xscale('log')
        
        # RMSE
        rmses = [explanation_data[eps]['root_mean_square_error'] for eps in epsilons]
        axes[1, 1].plot(epsilons, rmses, 'mo-', linewidth=2, markersize=8)
        axes[1, 1].set_xlabel('Privacy Budget (ε)')
        axes[1, 1].set_ylabel('Root Mean Square Error')
        axes[1, 1].set_title('Explanation Fidelity (RMSE)')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_xscale('log')
        
        plt.tight_layout()
        plt.savefig(os.path.join(fconfig.FL_RESULTS_PATH, 'privacy_utility_tradeoff.png'), dpi=300)
        plt.close()
    
    def _plot_per_class_performance(self):
        """Plot per-class performance comparison"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for idx, model_name in enumerate(['centralized', 'fl_standard', 'fl_dpx']):
            if model_name in self.results and 'performance' in self.results[model_name]:
                performance = self.results[model_name]['performance']
                
                classes = self.evaluation_data['classes']
                f1_scores = performance['f1_per_class']
                
                axes[idx].bar(range(len(classes)), f1_scores, alpha=0.7)
                axes[idx].set_xlabel('Class')
                axes[idx].set_ylabel('F1-Score')
                axes[idx].set_title(f'{model_name.upper()} - Per-Class F1-Score')
                axes[idx].set_xticks(range(len(classes)))
                axes[idx].set_xticklabels(classes, rotation=45, ha='right')
                axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(fconfig.FL_RESULTS_PATH, 'per_class_performance.png'), dpi=300)
        plt.close()
    
    def _plot_confusion_matrices(self):
        """Plot confusion matrices for all models"""
        classes = self.evaluation_data['classes']
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, model_name in enumerate(['centralized', 'fl_standard', 'fl_dpx']):
            if model_name in self.results and 'performance' in self.results[model_name]:
                performance = self.results[model_name]['performance']
                y_true = performance['y_true']
                y_pred = performance['y_pred']
                
                cm = confusion_matrix(y_true, y_pred)
                
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                           xticklabels=classes, yticklabels=classes,
                           ax=axes[idx])
                axes[idx].set_title(f'{model_name.upper()} - Confusion Matrix')
                axes[idx].set_xlabel('Predicted')
                axes[idx].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(os.path.join(fconfig.FL_RESULTS_PATH, 'confusion_matrices.png'), dpi=300)
        plt.close()
    
    def save_evaluation_results(self):
        """Save evaluation results to files"""
        os.makedirs(fconfig.FL_RESULTS_PATH, exist_ok=True)
        
        # Save raw results
        results_path = os.path.join(fconfig.FL_RESULTS_PATH, 'evaluation_results.pkl')
        with open(results_path, 'wb') as f:
            pickle.dump(self.results, f)
        
        # Save performance summary as CSV
        performance_data = []
        for model_name in ['centralized', 'fl_standard', 'fl_dpx']:
            if model_name in self.results and 'performance' in self.results[model_name]:
                perf = self.results[model_name]['performance']
                performance_data.append({
                    'model': model_name,
                    'accuracy': perf['accuracy'],
                    'precision': perf['precision'],
                    'recall': perf['recall'],
                    'f1_score': perf['f1_score']
                })
        
        if performance_data:
            df = pd.DataFrame(performance_data)
            df.to_csv(os.path.join(fconfig.FL_RESULTS_PATH, 'model_performance.csv'), index=False)
        
        # Save explanation quality results
        if 'fl_dpx' in self.results and 'explanation_quality' in self.results['fl_dpx']:
            explanation_data = []
            for epsilon, metrics in self.results['fl_dpx']['explanation_quality'].items():
                row = {'epsilon': epsilon}
                row.update(metrics)
                explanation_data.append(row)
            
            if explanation_data:
                df = pd.DataFrame(explanation_data)
                df.to_csv(os.path.join(fconfig.FL_RESULTS_PATH, 'explanation_quality.csv'), index=False)
        
        print(f"[INFO] Evaluation results saved to {fconfig.FL_RESULTS_PATH}")
    
    def generate_report(self):
        """Generate a comprehensive evaluation report"""
        report = []
        report.append("# Federated Learning with Differentially Private Explainability (FL-DPX)")
        report.append("## Evaluation Report")
        report.append("")
        
        # Performance summary
        report.append("### Model Performance Summary")
        report.append("| Model | Accuracy | Precision | Recall | F1-Score |")
        report.append("|-------|----------|-----------|--------|----------|")
        
        for model_name in ['centralized', 'fl_standard', 'fl_dpx']:
            if model_name in self.results and 'performance' in self.results[model_name]:
                perf = self.results[model_name]['performance']
                report.append(f"| {model_name.upper()} | {perf['accuracy']:.4f} | {perf['precision']:.4f} | {perf['recall']:.4f} | {perf['f1_score']:.4f} |")
        
        # Explanation quality
        if 'fl_dpx' in self.results and 'explanation_quality' in self.results['fl_dpx']:
            report.append("")
            report.append("### Privacy-Utility Tradeoff Analysis (FL-DPX)")
            report.append("| Epsilon | Feature Agreement | Kendall's Tau | MAE | RMSE |")
            report.append("|---------|------------------|---------------|-----|------|")
            
            for epsilon, metrics in sorted(self.results['fl_dpx']['explanation_quality'].items()):
                report.append(f"| {epsilon} | {metrics['feature_agreement']:.4f} | {metrics['kendall_tau']:.4f} | {metrics['mean_absolute_error']:.4f} | {metrics['root_mean_square_error']:.4f} |")
        
        # Save report
        report_path = os.path.join(fconfig.FL_RESULTS_PATH, 'evaluation_report.md')
        with open(report_path, 'w') as f:
            f.write('\n'.join(report))
        
        print(f"[INFO] Evaluation report saved to {report_path}")
        return '\n'.join(report)

def run_complete_evaluation():
    """Run the complete evaluation pipeline"""
    print("[INFO] Starting complete FL-DPX evaluation...")
    
    # Initialize framework
    framework = EvaluationFramework()
    
    # Run evaluation
    results = framework.run_comprehensive_evaluation()
    
    # Generate plots
    framework.generate_comparison_plots()
    
    # Generate report
    report = framework.generate_report()
    
    print("\n" + "="*50)
    print("EVALUATION COMPLETE")
    print("="*50)
    print(report)
    
    return framework, results

if __name__ == "__main__":
    run_complete_evaluation()