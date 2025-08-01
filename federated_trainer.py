import tensorflow as tf
import numpy as np
import os
import pickle
from model import build_model
import federated_config as fconfig
import config
from federated_data_utils import FederatedDataPartitioner

class FederatedLearningTrainer:
    """
    Federated Learning trainer for plant disease detection
    """
    
    def __init__(self, num_clients=fconfig.NUM_CLIENTS):
        self.num_clients = num_clients
        self.global_model = None
        self.client_models = {}
        self.training_history = []
        
    def create_client_model(self, n_classes):
        """Create a fresh model instance for clients"""
        return build_model(n_classes)
    
    def create_tf_dataset(self, x_data, y_data, batch_size=fconfig.BATCH_SIZE):
        """Create TensorFlow dataset from numpy arrays"""
        dataset = tf.data.Dataset.from_tensor_slices((x_data, y_data))
        return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    def train_client_model(self, client_id, client_data, global_weights=None):
        """Train a model on a single client's data"""
        print(f"[INFO] Training client {client_id}...")
        
        # Get number of classes from client data
        n_classes = client_data['y_train'].shape[1]
        
        # Create model
        model = self.create_client_model(n_classes)
        
        # Set global weights if provided (federated averaging)
        if global_weights is not None:
            model.set_weights(global_weights)
        
        # Create datasets
        train_dataset = self.create_tf_dataset(
            client_data['x_train'], 
            client_data['y_train']
        )
        val_dataset = self.create_tf_dataset(
            client_data['x_val'], 
            client_data['y_val']
        )
        
        # Compile model
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=fconfig.LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Train model
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=fconfig.CLIENT_EPOCHS,
            verbose=1
        )
        
        return {
            'model': model,
            'weights': model.get_weights(),
            'metrics': {
                'final_accuracy': history.history['accuracy'][-1],
                'final_val_accuracy': history.history['val_accuracy'][-1],
                'final_loss': history.history['loss'][-1],
                'final_val_loss': history.history['val_loss'][-1]
            },
            'samples': len(client_data['x_train'])
        }
    
    def federated_averaging(self, client_weights, client_samples):
        """Perform federated averaging of client weights"""
        print("[INFO] Performing federated averaging...")
        
        # Calculate total samples
        total_samples = sum(client_samples)
        
        # Initialize averaged weights
        averaged_weights = []
        
        # For each layer
        for layer_idx in range(len(client_weights[0])):
            layer_weights = []
            
            # Collect weights from all clients for this layer
            for client_idx in range(len(client_weights)):
                weight = client_weights[client_idx][layer_idx]
                layer_weights.append(weight)
            
            # Calculate weighted average
            weighted_layer = np.zeros_like(layer_weights[0])
            for client_idx, weight in enumerate(layer_weights):
                weight_factor = client_samples[client_idx] / total_samples
                weighted_layer += weight * weight_factor
            
            averaged_weights.append(weighted_layer)
        
        return averaged_weights
    
    def train_federated_model(self, client_data_dict, rounds=fconfig.ROUNDS):
        """Train model using federated learning"""
        print(f"[INFO] Starting federated learning with {rounds} rounds...")
        
        # Initialize global model
        first_client = list(client_data_dict.keys())[0]
        n_classes = client_data_dict[first_client]['y_train'].shape[1]
        
        self.global_model = self.create_client_model(n_classes)
        global_weights = self.global_model.get_weights()
        
        training_history = []
        
        for round_num in range(rounds):
            print(f"\n[ROUND {round_num + 1}/{rounds}]")
            
            # Select clients for this round (all clients for simplicity)
            selected_clients = list(client_data_dict.keys())
            
            # Train on each client
            client_weights = []
            client_samples_list = []
            client_metrics = []
            
            for client_id in selected_clients:
                client_result = self.train_client_model(
                    client_id, 
                    client_data_dict[client_id], 
                    global_weights
                )
                
                client_weights.append(client_result['weights'])
                client_samples_list.append(client_result['samples'])
                client_metrics.append(client_result['metrics'])
            
            # Perform federated averaging
            global_weights = self.federated_averaging(client_weights, client_samples_list)
            
            # Update global model
            self.global_model.set_weights(global_weights)
            
            # Evaluate global model
            round_metrics = self.evaluate_global_model(client_data_dict, global_weights)
            
            # Store round results
            round_history = {
                'round': round_num + 1,
                'client_metrics': client_metrics,
                'global_metrics': round_metrics
            }
            training_history.append(round_history)
            
            print(f"Global accuracy: {round_metrics['accuracy']:.4f}")
        
        self.training_history = training_history
        return training_history
    
    def evaluate_global_model(self, client_data_dict, global_weights=None):
        """Evaluate the global model on all client test data"""
        if global_weights is None:
            global_weights = self.global_model.get_weights()
        
        # Create evaluation model
        first_client = list(client_data_dict.keys())[0]
        n_classes = client_data_dict[first_client]['y_test'].shape[1]
        eval_model = self.create_client_model(n_classes)
        eval_model.set_weights(global_weights)
        
        # Collect all test data
        all_x_test = []
        all_y_test = []
        
        for client_data in client_data_dict.values():
            all_x_test.append(client_data['x_test'])
            all_y_test.append(client_data['y_test'])
        
        all_x_test = np.concatenate(all_x_test)
        all_y_test = np.concatenate(all_y_test)
        
        # Evaluate
        eval_dataset = self.create_tf_dataset(all_x_test, all_y_test)
        results = eval_model.evaluate(eval_dataset, verbose=0)
        
        return {
            'loss': results[0],
            'accuracy': results[1]
        }
    
    def save_federated_model(self, model_name='federated_model'):
        """Save the trained federated model"""
        if self.global_model is None:
            raise ValueError("No trained federated model to save")
        
        os.makedirs(fconfig.FEDERATED_MODEL_PATH, exist_ok=True)
        model_path = os.path.join(fconfig.FEDERATED_MODEL_PATH, f'{model_name}.h5')
        self.global_model.save(model_path)
        
        # Save training history
        history_path = os.path.join(fconfig.FEDERATED_MODEL_PATH, f'{model_name}_history.pkl')
        with open(history_path, 'wb') as f:
            pickle.dump(self.training_history, f)
        
        print(f"[INFO] Federated model saved to {model_path}")
        return model_path
    
    def load_federated_model(self, model_name='federated_model'):
        """Load a saved federated model"""
        model_path = os.path.join(fconfig.FEDERATED_MODEL_PATH, f'{model_name}.h5')
        if os.path.exists(model_path):
            self.global_model = tf.keras.models.load_model(model_path)
            
            # Load training history
            history_path = os.path.join(fconfig.FEDERATED_MODEL_PATH, f'{model_name}_history.pkl')
            if os.path.exists(history_path):
                with open(history_path, 'rb') as f:
                    self.training_history = pickle.load(f)
            
            print(f"[INFO] Federated model loaded from {model_path}")
            return True
        else:
            print(f"[ERROR] Model not found: {model_path}")
            return False

# Simple federated learning implementation without TFF for compatibility
def run_standard_federated_learning():
    """Run standard federated learning (non-private)"""
    print("[INFO] Running standard federated learning...")
    
    # Create federated data
    partitioner = FederatedDataPartitioner()
    client_data = partitioner.create_federated_data()
    
    # Initialize trainer
    trainer = FederatedLearningTrainer()
    
    # Train federated model
    history = trainer.train_federated_model(client_data)
    
    # Save model
    model_path = trainer.save_federated_model('fl_standard_model')
    
    return trainer, model_path, history

if __name__ == "__main__":
    run_standard_federated_learning()