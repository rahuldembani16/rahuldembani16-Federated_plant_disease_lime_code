#!/usr/bin/env python3
"""
FL-DPX Demonstration Script

This script provides a quick demonstration of the FL-DPX framework capabilities
without requiring full dataset or model training.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from dp_lime_explainer import DifferentiallyPrivateLIME
import federated_config as fconfig

def create_demo_data():
    """Create synthetic demo data for demonstration purposes"""
    # Create a simple synthetic image (plant leaf pattern)
    h, w = 64, 64
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    
    # Create a leaf-like pattern
    center_x, center_y = w//2, h//2
    radius = min(h, w) // 3
    
    # Distance from center
    dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    
    # Create leaf shape
    leaf = np.exp(-dist**2 / (2 * radius**2))
    
    # Add some texture
    texture = np.sin(x * 0.1) * np.cos(y * 0.1) * 0.3
    demo_image = leaf + texture
    
    # Normalize to [0, 1]
    demo_image = (demo_image - demo_image.min()) / (demo_image.max() - demo_image.min())
    
    # Convert to RGB
    demo_image_rgb = np.stack([demo_image] * 3, axis=-1)
    
    return demo_image_rgb

def create_demo_model():
    """Create a simple demo model for testing"""
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Flatten
    
    # Simple model for demo
    model = Sequential([
        Flatten(input_shape=(64, 64, 3)),
        Dense(128, activation='relu'),
        Dense(64, activation='relu'),
        Dense(10, activation='softmax')  # 10 classes for demo
    ])
    
    # Compile model
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Set dummy weights
    model.set_weights([np.random.randn(*w.shape) * 0.1 for w in model.get_weights()])
    
    return model

def demo_dp_lime():
    """Demonstrate DP-LIME functionality"""
    print("=" * 60)
    print("FL-DPX DEMONSTRATION")
    print("=" * 60)
    
    # Create demo data
    demo_image = create_demo_data()
    demo_model = create_demo_model()
    
    print("[DEMO] Created synthetic plant leaf image")
    print(f"[DEMO] Image shape: {demo_image.shape}")
    
    # Test different epsilon values
    epsilon_values = [0.1, 1.0, 5.0]
    
    results = {}
    for epsilon in epsilon_values:
        print(f"\n[DEMO] Testing DP-LIME with ε={epsilon}")
        
        # Create DP explainer
        dp_explainer = DifferentiallyPrivateLIME(epsilon=epsilon)
        
        # Generate explanation
        dp_result = dp_explainer.explain_with_dp(
            demo_model, 
            demo_image, 
            top_labels=3,
            num_features=8
        )
        
        # Compare explanations
        comparison = dp_explainer.compare_explanations(dp_result)
        results[epsilon] = comparison
        
        print(f"  Feature Agreement: {comparison['feature_agreement']:.3f}")
        print(f"  Kendall's Tau: {comparison['kendall_tau']:.3f}")
        print(f"  Mean Absolute Error: {comparison['mean_absolute_error']:.3f}")
    
    # Create visualization
    create_demo_visualization(demo_image, results)
    
    return results

def create_demo_visualization(image, results):
    """Create demonstration visualization"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('FL-DPX Privacy-Utility Tradeoff Demonstration', fontsize=16)
    
    # Original image
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Demo Plant Leaf Image')
    axes[0, 0].axis('off')
    
    # Privacy-utility tradeoff plot
    epsilons = list(results.keys())
    agreements = [results[eps]['feature_agreement'] for eps in epsilons]
    taus = [results[eps]['kendall_tau'] for eps in epsilons]
    maes = [results[eps]['mean_absolute_error'] for eps in epsilons]
    
    axes[0, 1].plot(epsilons, agreements, 'bo-', label='Feature Agreement', linewidth=2)
    axes[0, 1].set_xlabel('Privacy Budget (ε)')
    axes[0, 1].set_ylabel('Feature Agreement')
    axes[0, 1].set_title('Privacy vs Utility Tradeoff')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(epsilons, taus, 'ro-', label="Kendall's Tau", linewidth=2)
    axes[1, 0].set_xlabel('Privacy Budget (ε)')
    axes[1, 0].set_ylabel("Kendall's Tau")
    axes[1, 0].set_title('Rank Correlation')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(epsilons, maes, 'go-', label='MAE', linewidth=2)
    axes[1, 1].set_xlabel('Privacy Budget (ε)')
    axes[1, 1].set_ylabel('Mean Absolute Error')
    axes[1, 1].set_title('Explanation Fidelity')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save demo
    demo_path = os.path.join(fconfig.FL_RESULTS_PATH, 'demo_fl_dpx.png')
    os.makedirs(os.path.dirname(demo_path), exist_ok=True)
    plt.savefig(demo_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"[DEMO] Visualization saved to: {demo_path}")

def demo_data_partitioning():
    """Demonstrate federated data partitioning"""
    print("\n" + "=" * 60)
    print("FEDERATED DATA PARTITIONING DEMONSTRATION")
    print("=" * 60)
    
    from federated_data_utils import FederatedDataPartitioner
    
    # Create partitioner
    partitioner = FederatedDataPartitioner(num_clients=3)
    
    # Demonstrate IID partitioning
    print("[DEMO] Creating IID federated data...")
    try:
        # Create synthetic data for demo
        x_data = np.random.rand(300, 64, 64, 3)
        y_data = np.eye(10)[np.random.choice(10, 300)]
        
        client_data = partitioner.partition_data_iid(x_data, y_data)
        
        print("[DEMO] IID Partitioning Results:")
        for client_id, data in client_data.items():
            print(f"  {client_id}: {len(data['x_train'])} training samples")
            
    except Exception as e:
        print(f"[DEMO] Note: Real dataset required for full demonstration: {e}")

def demo_framework_capabilities():
    """Demonstrate framework capabilities"""
    print("\n" + "=" * 60)
    print("FRAMEWORK CAPABILITIES OVERVIEW")
    print("=" * 60)
    
    capabilities = [
        "✅ Federated Learning Training",
        "✅ Differentially Private LIME Explanations",
        "✅ Privacy-Utility Tradeoff Analysis",
        "✅ Comprehensive Evaluation Framework",
        "✅ Visual Comparison Plots",
        "✅ Configurable Privacy Budgets",
        "✅ IID and Non-IID Data Distribution",
        "✅ Model Performance Metrics",
        "✅ Explanation Quality Metrics",
        "✅ Automated Report Generation"
    ]
    
    for capability in capabilities:
        print(capability)
    
    print(f"\n[DEMO] Configuration file: federated_config.py")
    print(f"[DEMO] Results directory: {fconfig.FL_RESULTS_PATH}")

def run_complete_demo():
    """Run complete demonstration"""
    print("Starting FL-DPX Framework Demonstration...")
    
    # Setup environment
    os.makedirs(fconfig.FL_RESULTS_PATH, exist_ok=True)
    
    # Run demonstrations
    demo_framework_capabilities()
    demo_data_partitioning()
    demo_results = demo_dp_lime()
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE")
    print("=" * 60)
    print("Next steps:")
    print("1. Run: python fl_dpx_main.py --mode full")
    print("2. Check results in:", fconfig.FL_RESULTS_PATH)
    print("3. Review FL_DPX_README.md for detailed usage")
    
    return demo_results

if __name__ == "__main__":
    run_complete_demo()