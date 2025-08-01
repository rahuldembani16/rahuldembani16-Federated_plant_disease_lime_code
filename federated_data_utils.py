import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from data_loader import load_dataset, prepare_data
import federated_config as fconfig

class FederatedDataPartitioner:
    """
    Utility class for partitioning data across federated clients
    """
    
    def __init__(self, num_clients=fconfig.NUM_CLIENTS, distribution=fconfig.DATA_DISTRIBUTION):
        self.num_clients = num_clients
        self.distribution = distribution
        self.client_data = {}
        
    def load_centralized_data(self):
        """Load the complete dataset for partitioning"""
        print("[INFO] Loading centralized dataset for federated partitioning...")
        image_list, label_list = load_dataset()
        
        if not image_list or not label_list:
            raise ValueError("Failed to load dataset")
            
        # Use prepare_data to get proper preprocessing
        x_data = np.array(image_list, dtype=np.float16) / 255.0
        
        # Load label binarizer
        from sklearn.preprocessing import LabelBinarizer
        label_binarizer = LabelBinarizer()
        y_data = label_binarizer.fit_transform(label_list)
        
        # Save label binarizer for federated use
        os.makedirs(fconfig.FEDERATED_MODEL_PATH, exist_ok=True)
        pickle.dump(label_binarizer, 
                   open(os.path.join(fconfig.FEDERATED_MODEL_PATH, 'federated_label_transform.pkl'), 'wb'))
        
        return x_data, y_data, label_binarizer.classes_
    
    def partition_data_iid(self, x_data, y_data):
        """Partition data in an IID (Independent and Identically Distributed) manner"""
        print(f"[INFO] Partitioning data in IID manner across {self.num_clients} clients...")
        
        # Split data into train/test first
        x_train, x_test, y_train, y_test = train_test_split(
                x_data, y_data, test_size=fconfig.TEST_SPLIT, random_state=fconfig.RANDOM_SEED
            )
        
        # Further split train into validation
        x_train, x_val, y_train, y_val = train_test_split(
            x_train, y_train, test_size=fconfig.VALIDATION_SPLIT, random_state=fconfig.RANDOM_SEED
        )
        
        # Calculate samples per client
        total_samples = len(x_train)
        samples_per_client = total_samples // self.num_clients
        
        # Create indices for each client
        indices = np.random.permutation(len(x_train))
        
        client_data = {}
        for i in range(self.num_clients):
            start_idx = i * samples_per_client
            end_idx = start_idx + samples_per_client if i < self.num_clients - 1 else len(x_train)
            
            client_indices = indices[start_idx:end_idx]
            
            client_data[f'client_{i}'] = {
                'x_train': x_train[client_indices],
                'y_train': y_train[client_indices],
                'x_val': x_val,
                'y_val': y_val,
                'x_test': x_test,
                'y_test': y_test
            }
            
            print(f"Client {i}: {len(client_indices)} training samples")
        
        return client_data
    
    def partition_data_non_iid(self, x_data, y_data):
        """Partition data in a non-IID manner (by class distribution)"""
        print(f"[INFO] Partitioning data in non-IID manner across {self.num_clients} clients...")
        
        # Get unique classes
        unique_classes = np.unique(np.argmax(y_data, axis=1))
        
        # Group data by class
        class_data = {}
        for class_idx in unique_classes:
            class_mask = np.argmax(y_data, axis=1) == class_idx
            class_data[class_idx] = {
                'x': x_data[class_mask],
                'y': y_data[class_mask]
            }
        
        client_data = {}
        
        # Assign classes to clients with overlap
        for i in range(self.num_clients):
            # Each client gets a subset of classes
            num_classes_per_client = max(2, len(unique_classes) // 2)
            client_classes = np.random.choice(
                unique_classes, 
                size=min(num_classes_per_client, len(unique_classes)), 
                replace=False
            )
            
            client_x, client_y = [], []
            
            for class_idx in client_classes:
                class_samples = class_data[class_idx]
                
                # Take a portion of this class's data
                n_samples = min(
                    len(class_samples['x']) // self.num_clients,
                    max(50, len(class_samples['x']) // (self.num_clients * 2))
                )
                
                if n_samples > 0:
                    indices = np.random.choice(
                        len(class_samples['x']), 
                        size=min(n_samples, len(class_samples['x'])), 
                        replace=False
                    )
                    
                    client_x.append(class_samples['x'][indices])
                    client_y.append(class_samples['y'][indices])
            
            if client_x:
                client_x = np.concatenate(client_x)
                client_y = np.concatenate(client_y)
                
                # Split into train/val/test for this client
                x_train, x_temp, y_train, y_temp = train_test_split(
                    client_x, client_y, test_size=0.3, random_state=fconfig.RANDOM_SEED
                )
                x_val, x_test, y_val, y_test = train_test_split(
                    x_temp, y_temp, test_size=0.5, random_state=fconfig.RANDOM_SEED
                )
                
                client_data[f'client_{i}'] = {
                    'x_train': x_train,
                    'y_train': y_train,
                    'x_val': x_val,
                    'y_val': y_val,
                    'x_test': x_test,
                    'y_test': y_test
                }
                
                print(f"Client {i}: {len(x_train)} training samples from {len(client_classes)} classes")
        
        return client_data
    
    def create_federated_data(self):
        """Create federated data partitions and save to disk"""
        print("[INFO] Creating federated data partitions...")
        
        # Load centralized data
        x_data, y_data, classes = self.load_centralized_data()
        
        # Partition data based on distribution type
        if self.distribution == 'iid':
            self.client_data = self.partition_data_iid(x_data, y_data)
        elif self.distribution == 'non_iid':
            self.client_data = self.partition_data_non_iid(x_data, y_data)
        else:
            raise ValueError(f"Unknown distribution type: {self.distribution}")
        
        # Save client data to disk
        os.makedirs(fconfig.CLIENT_DATA_PATH, exist_ok=True)
        for client_id, data in self.client_data.items():
            client_path = os.path.join(fconfig.CLIENT_DATA_PATH, f'{client_id}.pkl')
            with open(client_path, 'wb') as f:
                pickle.dump(data, f)
        
        print(f"[INFO] Federated data created and saved to {fconfig.CLIENT_DATA_PATH}")
        return self.client_data
    
    def load_client_data(self, client_id):
        """Load data for a specific client"""
        client_path = os.path.join(fconfig.CLIENT_DATA_PATH, f'{client_id}.pkl')
        if os.path.exists(client_path):
            with open(client_path, 'rb') as f:
                return pickle.load(f)
        else:
            raise FileNotFoundError(f"Client data not found: {client_path}")
    
    def get_global_test_data(self):
        """Get global test data for final evaluation"""
        # Use test data from first client (all clients have same test set in IID)
        if not self.client_data:
            self.create_federated_data()
        
        first_client = list(self.client_data.keys())[0]
        return {
            'x_test': self.client_data[first_client]['x_test'],
            'y_test': self.client_data[first_client]['y_test']
        }