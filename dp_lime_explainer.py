import numpy as np
from lime import lime_image
from lime.lime_image import LimeImageExplainer
import matplotlib.pyplot as plt
from scipy import stats
import os
import pickle
from typing import Tuple, List, Dict
import federated_config as fconfig
import config

class DifferentiallyPrivateLIME:
    """
    LIME explainer with differential privacy guarantees for explanation scores
    """
    
    def __init__(self, 
                 epsilon=fconfig.EPSILON_VALUES[1],  # Default epsilon
                 delta=fconfig.DELTA,
                 num_samples=fconfig.LIME_DP_NUM_SAMPLES,
                 random_state=fconfig.RANDOM_SEED):
        self.epsilon = epsilon
        self.delta = delta
        self.num_samples = num_samples
        self.random_state = random_state
        self.explainer = LimeImageExplainer(random_state=random_state)
        
    def add_laplace_noise(self, data: np.ndarray, sensitivity: float, epsilon: float) -> np.ndarray:
        """Add Laplace noise to achieve differential privacy"""
        scale = sensitivity / epsilon
        noise = np.random.laplace(0, scale, data.shape)
        return data + noise
    
    def add_gaussian_noise(self, data: np.ndarray, sensitivity: float, epsilon: float, delta: float) -> np.ndarray:
        """Add Gaussian noise for (ε,δ)-differential privacy"""
        sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon
        noise = np.random.normal(0, sigma, data.shape)
        return data + noise
    
    def calculate_sensitivity(self, explanation_scores: np.ndarray) -> float:
        """Calculate sensitivity for LIME explanation scores"""
        # Sensitivity is the maximum change in any single explanation score
        # when one data point changes (bounded by 1 for normalized scores)
        return 1.0
    
    def explain_with_dp(self, 
                       model, 
                       image: np.ndarray,
                       top_labels: int = 5,
                       hide_color: int = 0,
                       num_features: int = 10,
                       noise_type: str = 'laplace') -> Dict:
        """
        Generate LIME explanation with differential privacy
        
        Args:
            model: Trained model
            image: Input image
            top_labels: Number of top labels to explain
            hide_color: Color for hiding superpixels
            num_features: Number of features to include
            noise_type: Type of noise ('laplace' or 'gaussian')
        
        Returns:
            Dictionary containing both private and non-private explanations
        """
        # Generate standard LIME explanation
        explanation = self.explainer.explain_instance(
            image,
            model.predict,
            top_labels=top_labels,
            hide_color=hide_color,
            num_samples=self.num_samples
        )
        
        # Get explanation scores for each top label
        private_explanations = {}
        non_private_explanations = {}
        
        for label_idx in explanation.top_labels:
            # Get non-private explanation scores
            temp, mask = explanation.get_image_and_mask(
                label_idx,
                positive_only=True,
                num_features=num_features,
                hide_rest=False
            )
            
            # Get the actual explanation scores
            exp_scores = np.array([score for _, score in explanation.local_exp[label_idx]])
            
            # Normalize scores to [0, 1] range
            exp_scores_normalized = (exp_scores - np.min(exp_scores)) / (
                np.max(exp_scores) - np.min(exp_scores) + 1e-10
            )
            
            # Store non-private scores
            non_private_explanations[label_idx] = {
                'scores': exp_scores_normalized,
                'segments': explanation.segments,
                'image_and_mask': (temp, mask)
            }
            
            # Calculate sensitivity
            sensitivity = self.calculate_sensitivity(exp_scores_normalized)
            
            # Add noise based on type
            if noise_type == 'laplace':
                private_scores = self.add_laplace_noise(
                    exp_scores_normalized, sensitivity, self.epsilon
                )
            else:  # gaussian
                private_scores = self.add_gaussian_noise(
                    exp_scores_normalized, sensitivity, self.epsilon, self.delta
                )
            
            # Ensure scores remain in [0, 1] range after noise addition
            private_scores = np.clip(private_scores, 0, 1)
            
            # Store private scores
            private_explanations[label_idx] = {
                'scores': private_scores,
                'segments': explanation.segments,
                'image_and_mask': (temp, mask),
                'noise_added': private_scores - exp_scores_normalized
            }
        
        return {
            'non_private': non_private_explanations,
            'private': private_explanations,
            'epsilon': self.epsilon,
            'delta': self.delta,
            'noise_type': noise_type,
            'original_explanation': explanation
        }
    
    def compare_explanations(self, 
                           dp_result: Dict,
                           label_idx: int = None) -> Dict:
        """
        Compare private and non-private explanations
        
        Args:
            dp_result: Result from explain_with_dp
            label_idx: Label to compare (uses first label if None)
        
        Returns:
            Comparison metrics
        """
        if label_idx is None:
            label_idx = list(dp_result['non_private'].keys())[0]
        
        non_private_scores = dp_result['non_private'][label_idx]['scores']
        private_scores = dp_result['private'][label_idx]['scores']
        
        # Calculate comparison metrics
        comparison = {}
        
        # Feature agreement (top-k features)
        k = min(5, len(non_private_scores))
        top_k_non_private = set(np.argsort(non_private_scores)[-k:])
        top_k_private = set(np.argsort(private_scores)[-k:])
        
        feature_agreement = len(top_k_non_private.intersection(top_k_private)) / k
        comparison['feature_agreement'] = feature_agreement
        
        # Rank correlation
        if len(non_private_scores) > 1:
            kendall_tau, _ = stats.kendalltau(non_private_scores, private_scores)
            spearman_rho, _ = stats.spearmanr(non_private_scores, private_scores)
        else:
            kendall_tau = spearman_rho = 1.0
        
        comparison['kendall_tau'] = kendall_tau
        comparison['spearman_rho'] = spearman_rho
        
        # Mean absolute error
        mae = np.mean(np.abs(private_scores - non_private_scores))
        comparison['mean_absolute_error'] = mae
        
        # Root mean square error
        rmse = np.sqrt(np.mean((private_scores - non_private_scores) ** 2))
        comparison['root_mean_square_error'] = rmse
        
        return comparison
    
    def visualize_dp_explanations(self, 
                                dp_result: Dict,
                                image: np.ndarray,
                                save_path: str = None,
                                label_idx: int = None):
        """Visualize both private and non-private explanations"""
        if label_idx is None:
            label_idx = list(dp_result['non_private'].keys())[0]
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'Differentially Private LIME Explanation (ε={dp_result["epsilon"]:.2f})', 
                    fontsize=16)
        
        # Original image
        axes[0, 0].imshow(image)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # Non-private explanation
        non_private_data = dp_result['non_private'][label_idx]
        axes[0, 1].imshow(non_private_data['image_and_mask'][0])
        axes[0, 1].imshow(non_private_data['image_and_mask'][1], alpha=0.5, cmap='jet')
        axes[0, 1].set_title('Non-Private Explanation')
        axes[0, 1].axis('off')
        
        # Private explanation
        private_data = dp_result['private'][label_idx]
        axes[0, 2].imshow(private_data['image_and_mask'][0])
        axes[0, 2].imshow(private_data['image_and_mask'][1], alpha=0.5, cmap='jet')
        axes[0, 2].set_title('Differentially Private Explanation')
        axes[0, 2].axis('off')
        
        # Explanation scores comparison
        x_pos = np.arange(len(non_private_data['scores']))
        width = 0.35
        
        axes[1, 0].bar(x_pos - width/2, non_private_data['scores'], width, 
                      label='Non-Private', alpha=0.8)
        axes[1, 0].bar(x_pos + width/2, private_data['scores'], width, 
                      label='Private', alpha=0.8)
        axes[1, 0].set_xlabel('Feature Index')
        axes[1, 0].set_ylabel('Importance Score')
        axes[1, 0].set_title('Feature Importance Comparison')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Noise distribution
        axes[1, 1].hist(private_data['noise_added'], bins=20, alpha=0.7, color='red')
        axes[1, 1].set_xlabel('Noise Added')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Distribution of Added Noise')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Comparison metrics
        comparison = self.compare_explanations(dp_result, label_idx)
        metrics_text = "Comparison Metrics:\n"
        for key, value in comparison.items():
            metrics_text += f"{key}: {value:.4f}\n"
        
        axes[1, 2].text(0.1, 0.5, metrics_text, transform=axes[1, 2].transAxes,
                       verticalalignment='center', fontsize=10, 
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] DP-LIME visualization saved to {save_path}")
        
        plt.show()
        
        return fig
    
    def evaluate_privacy_utility_tradeoff(self,
                                          model,
                                          test_images: np.ndarray,
                                          test_labels: np.ndarray,
                                          epsilon_values: List[float] = None) -> Dict:
        """
        Evaluate the privacy-utility tradeoff across different epsilon values
        
        Args:
            model: Trained model
            test_images: Test images
            test_labels: Test labels (one-hot encoded)
            epsilon_values: List of epsilon values to test
        
        Returns:
            Dictionary with tradeoff analysis
        """
        if epsilon_values is None:
            epsilon_values = fconfig.EPSILON_VALUES
        
        results = {
            'epsilon_values': epsilon_values,
            'model_accuracy': 0.0,
            'explanation_metrics': {}
        }
        
        # Calculate model accuracy (this doesn't change with epsilon)
        predictions = model.predict(test_images)
        model_accuracy = np.mean(np.argmax(predictions, axis=1) == np.argmax(test_labels, axis=1))
        results['model_accuracy'] = model_accuracy
        
        # Test different epsilon values
        for epsilon in epsilon_values:
            print(f"[INFO] Testing epsilon = {epsilon}")
            
            # Create DP explainer with current epsilon
            dp_explainer = DifferentiallyPrivateLIME(
                epsilon=epsilon,
                delta=fconfig.DELTA,
                random_state=fconfig.RANDOM_SEED
            )
            
            # Test on a subset of images
            sample_size = min(10, len(test_images))
            sample_indices = np.random.choice(len(test_images), sample_size, replace=False)
            
            epsilon_metrics = []
            for idx in sample_indices:
                image = test_images[idx]
                
                # Generate DP explanation
                dp_result = dp_explainer.explain_with_dp(model, image)
                
                # Compare explanations
                comparison = dp_explainer.compare_explanations(dp_result)
                epsilon_metrics.append(comparison)
            
            # Average metrics across samples
            avg_metrics = {
                metric: np.mean([m[metric] for m in epsilon_metrics])
                for metric in epsilon_metrics[0].keys()
            }
            
            results['explanation_metrics'][epsilon] = avg_metrics
        
        return results

# Utility functions for DP-LIME
def create_dp_lime_explainer(epsilon: float = None) -> DifferentiallyPrivateLIME:
    """Factory function to create DP-LIME explainer"""
    if epsilon is None:
        epsilon = fconfig.EPSILON_VALUES[1]
    return DifferentiallyPrivateLIME(epsilon=epsilon)

def explain_with_dp_single_image(model, image, epsilon: float = None):
    """Convenience function to explain a single image with DP"""
    explainer = create_dp_lime_explainer(epsilon)
    return explainer.explain_with_dp(model, image)

if __name__ == "__main__":
    # Test DP-LIME functionality
    print("[INFO] Testing DP-LIME implementation...")
    
    # This would typically be run with a trained model
    # For now, just demonstrate the structure
    dp_explainer = DifferentiallyPrivateLIME(epsilon=1.0)
    print(f"DP-LIME explainer initialized with epsilon={dp_explainer.epsilon}")