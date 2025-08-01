#!/usr/bin/env python3
"""
Federated Learning with Differentially Private Explainability (FL-DPX)
Main orchestration script

This script provides a complete pipeline for:
1. Creating federated data partitions
2. Training centralized, FL standard, and FL-DPX models
3. Evaluating all models with comprehensive metrics
4. Generating privacy-utility tradeoff analysis
"""

import os
import argparse
import warnings
warnings.filterwarnings('ignore')

from federated_data_utils import FederatedDataPartitioner
from federated_trainer import run_standard_federated_learning
from evaluation_framework import EvaluationFramework, run_complete_evaluation
from dp_lime_explainer import DifferentiallyPrivateLIME
import federated_config as fconfig
import config

class FLDpxOrchestrator:
    """
    Main orchestrator for FL-DPX pipeline
    """
    
    def __init__(self):
        self.data_partitioner = None
        self.evaluation_framework = None
        
    def setup_environment(self):
        """Setup necessary directories and environment"""
        print("[INFO] Setting up FL-DPX environment...")
        
        directories = [
            fconfig.FEDERATED_MODEL_PATH,
            fconfig.CLIENT_DATA_PATH,
            fconfig.FL_RESULTS_PATH
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            print(f"[INFO] Created directory: {directory}")
    
    def create_federated_data(self, distribution='iid', num_clients=None):
        """Create federated data partitions"""
        print(f"[INFO] Creating federated data with {distribution} distribution...")
        
        if num_clients is None:
            num_clients = fconfig.NUM_CLIENTS
        
        self.data_partitioner = FederatedDataPartitioner(
            num_clients=num_clients,
            distribution=distribution
        )
        
        client_data = self.data_partitioner.create_federated_data()
        print(f"[INFO] Created federated data for {len(client_data)} clients")
        
        return client_data
    
    def train_centralized_baseline(self):
        """Train centralized baseline model (delegates to train.py)"""
        print("[INFO] Training centralized baseline model...")
        print("[INFO] Please run: python train.py")
        print("[INFO] This will create the centralized baseline model")
        
        # Check if centralized model exists
        centralized_model_path = os.path.join(fconfig.FEDERATED_MODEL_PATH, 'centralized_model.h5')
        return centralized_model_path
    
    def train_fl_standard(self):
        """Train standard federated learning model"""
        print("[INFO] Training standard federated learning model...")
        
        try:
            trainer, model_path, history = run_standard_federated_learning()
            print(f"[INFO] FL standard model trained and saved to: {model_path}")
            return model_path
        except Exception as e:
            print(f"[ERROR] Failed to train FL standard model: {e}")
            return None
    
    def train_fl_dpx(self):
        """Train FL-DPX model (same as FL standard, but with DP explanations)"""
        print("[INFO] Training FL-DPX model...")
        
        # FL-DPX uses the same federated training as FL standard
        # The difference is in the explanation generation phase
        return self.train_fl_standard()
    
    def run_privacy_utility_analysis(self, model, num_samples=20):
        """Run privacy-utility tradeoff analysis"""
        print("[INFO] Running privacy-utility tradeoff analysis...")
        
        dp_explainer = DifferentiallyPrivateLIME()
        
        # Get test data
        if self.data_partitioner is None:
            self.data_partitioner = FederatedDataPartitioner()
        
        global_test = self.data_partitioner.get_global_test_data()
        
        # Run tradeoff analysis
        tradeoff_results = dp_explainer.evaluate_privacy_utility_tradeoff(
            model, 
            global_test['x_test'], 
            global_test['y_test'],
            num_samples=num_samples
        )
        
        return tradeoff_results
    
    def generate_demo_explanations(self, model, num_images=3):
        """Generate demonstration explanations for different epsilon values"""
        print("[INFO] Generating demonstration explanations...")
        
        # Get test data
        if self.data_partitioner is None:
            self.data_partitioner = FederatedDataPartitioner()
        
        global_test = self.data_partitioner.get_global_test_data()
        
        # Sample images
        import numpy as np
        sample_indices = np.random.choice(
            len(global_test['x_test']), 
            min(num_images, len(global_test['x_test'])), 
            replace=False
        )
        
        for epsilon in fconfig.EPSILON_VALUES[:3]:  # Use first 3 epsilon values
            print(f"[INFO] Generating explanations for epsilon={epsilon}")
            
            dp_explainer = DifferentiallyPrivateLIME(epsilon=epsilon)
            
            for i, idx in enumerate(sample_indices):
                image = global_test['x_test'][idx]
                
                # Generate explanation
                dp_result = dp_explainer.explain_with_dp(model, image)
                
                # Save visualization
                save_path = os.path.join(
                    fconfig.FL_RESULTS_PATH, 
                    f'demo_explanation_epsilon_{epsilon}_image_{i}.png'
                )
                dp_explainer.visualize_dp_explanations(dp_result, image, save_path)
    
    def run_complete_pipeline(self, 
                            create_data=True,
                            train_models=True,
                            run_evaluation=True,
                            generate_plots=True,
                            distribution='iid'):
        """Run the complete FL-DPX pipeline"""
        print("="*60)
        print("FL-DPX COMPLETE PIPELINE")
        print("="*60)
        
        # Setup environment
        self.setup_environment()
        
        # Create federated data
        if create_data:
            self.create_federated_data(distribution=distribution)
        
        # Train models
        if train_models:
            print("\n[=== Model Training Phase ===]")
            
            # Check for centralized model
            centralized_path = os.path.join(config.CNN_MODEL_PATH, config.BEST_MODEL_FILE)
            if not os.path.exists(centralized_path):
                print("[WARNING] Centralized model not found. Please run:")
                print("          python train.py")
                print("[INFO] Skipping centralized model training...")
            
            # Train FL models
            fl_model_path = self.train_fl_standard()
            if fl_model_path:
                print("[INFO] FL models trained successfully")
            else:
                print("[ERROR] Failed to train FL models")
                return
        
        # Run evaluation
        if run_evaluation:
            print("\n[=== Evaluation Phase ===]")
            framework, results = run_complete_evaluation()
            
            # Generate demo explanations
            try:
                fl_model = framework.load_fl_dpx_model()
                self.generate_demo_explanations(fl_model)
            except Exception as e:
                print(f"[WARNING] Could not generate demo explanations: {e}")
        
        # Generate final report
        print("\n[=== Final Report ===]")
        print("Complete FL-DPX pipeline has been executed!")
        print(f"Results saved to: {fconfig.FL_RESULTS_PATH}")
        print("\nNext steps:")
        print("1. Check the evaluation results in the results folder")
        print("2. Review the generated plots for insights")
        print("3. Analyze the privacy-utility tradeoff")
        print("4. Consider running with different epsilon values")

def main():
    """Main CLI interface"""
    parser = argparse.ArgumentParser(description='FL-DPX Pipeline')
    parser.add_argument('--mode', choices=['setup', 'data', 'train', 'evaluate', 'full'],
                       default='full', help='Pipeline mode')
    parser.add_argument('--distribution', choices=['iid', 'non_iid'], default='iid',
                       help='Data distribution strategy')
    parser.add_argument('--num-clients', type=int, default=fconfig.NUM_CLIENTS,
                       help='Number of federated clients')
    parser.add_argument('--epsilon', type=float, default=None,
                       help='Privacy budget for DP-LIME')
    parser.add_argument('--samples', type=int, default=20,
                       help='Number of samples for privacy-utility analysis')
    
    args = parser.parse_args()
    
    # Initialize orchestrator
    orchestrator = FLDpxOrchestrator()
    
    if args.mode == 'setup':
        orchestrator.setup_environment()
        
    elif args.mode == 'data':
        orchestrator.create_federated_data(distribution=args.distribution, num_clients=args.num_clients)
        
    elif args.mode == 'train':
        orchestrator.setup_environment()
        orchestrator.train_fl_standard()
        
    elif args.mode == 'evaluate':
        framework = EvaluationFramework()
        framework.run_comprehensive_evaluation()
        framework.generate_comparison_plots()
        
    elif args.mode == 'full':
        orchestrator.run_complete_pipeline(distribution=args.distribution)

if __name__ == "__main__":
    main()