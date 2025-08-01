# Configuration settings for Federated Learning with Differentially Private Explainability (FL-DPX)

# Federated Learning Parameters
NUM_CLIENTS = 5  # Number of simulated farms/clients
ROUNDS = 10  # Number of federated training rounds
CLIENT_EPOCHS = 5  # Local training epochs per round
BATCH_SIZE = 32
LEARNING_RATE = 1e-3

# Differential Privacy Parameters
EPSILON_VALUES = [0.1, 1.0, 5.0, 10.0]  # Privacy budget values for evaluation
DELTA = 1e-5  # Delta parameter for (ε,δ)-differential privacy
NOISE_MULTIPLIER = 1.0  # Multiplier for noise addition

# LIME with DP Parameters
LIME_DP_NUM_SAMPLES = 1000  # Samples for DP-LIME
LIME_DP_TOP_FEATURES = 10  # Number of top features to consider
LIME_DP_NOISE_SCALE = 1.0  # Scale parameter for Laplace noise

# Federated Model Paths
FEDERATED_MODEL_PATH = './federated_models'
CLIENT_DATA_PATH = './federated_data'
FL_RESULTS_PATH = './federated_results'

# Evaluation Parameters
RANDOM_SEED = 42
TEST_SPLIT = 0.2
VALIDATION_SPLIT = 0.1

# Comparison Models
MODEL_CENTRALIZED = 'centralized'
MODEL_FL_STANDARD = 'fl_standard'
MODEL_FL_DPX = 'fl_dpx'

# Metrics to track
METRICS = ['accuracy', 'precision', 'recall', 'f1_score']
EXPLANATION_METRICS = ['feature_agreement', 'kendall_tau', 'spearman_rho']

# Data distribution strategy
DATA_DISTRIBUTION = 'iid'  # 'iid' or 'non_iid'
MIN_SAMPLES_PER_CLIENT = 100  # Minimum samples per client for non-IID distribution