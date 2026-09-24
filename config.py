NUM_CLIENTS = 5

# Start with 3 rounds on CPU. Change to 10 after testing.
NUM_ROUNDS = 10

LOCAL_EPOCHS = 1
BATCH_SIZE = 64
LEARNING_RATE = 0.001
RANDOM_SEED = 42

DATA_FLAG = "pathmnist"
NUM_CLASSES = 9

# Data experiment: "iid" or "dirichlet".
DATA_PARTITION = "dirichlet"
DIRICHLET_ALPHA = 0.5

# Fraction of clients selected in every round. Use 1.0 for no dropout.
PARTICIPATION_RATE = 1.0
MIN_CLIENTS_PER_ROUND = 2

# Repeat final experiments with several seeds, e.g. (42, 43, 44).
EXPERIMENT_SEEDS = (42,)

# CKKS parameters are recorded with every experiment.
CKKS_POLY_MODULUS_DEGREE = 2**14
CKKS_SCALE_BITS = 40
CKKS_QI_SIZES = [60, 40, 40, 60]

