import os

RANDOM_SEED = 42
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.environ.get("CICIDS2017_DIR", "/kaggle/input/network-intrusion-dataset")

PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
TABLES_DIR = os.path.join(BASE_DIR, "results", "tables")
FIGURES_DIR = os.path.join(BASE_DIR, "results", "figures")

# Data splitting (chronological, by day)
TRAIN_VAL_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
]
VAL_FRACTION_OF_MONDAY = 0.20

TEST_FILES = [
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]

USE_SIGNED_LOG1P = True

LABEL_CLEAN_MAP = {
    "Web Attack \x96 Brute Force": "Web Attack - Brute Force",
    "Web Attack \x96 XSS": "Web Attack - XSS",
    "Web Attack \x96 Sql Injection": "Web Attack - SQL Injection",
    "Web Attack  Brute Force": "Web Attack - Brute Force",
    "Web Attack  XSS": "Web Attack - XSS",
    "Web Attack  Sql Injection": "Web Attack - SQL Injection",
}

# Model hyperparameters
ENCODER_DIMS = [128, 64]
LATENT_DIM = 32
DECODER_DIMS = [64, 128]

NUM_TOKENS = 8
TOKEN_MODEL_DIM = 32
NUM_HEADS = 4
FF_DIM = 64
ATTN_DROPOUT = 0.1

DROPOUT_RATE = 0.4
LEARNING_RATE = 5e-4
BATCH_SIZE = 512
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10

LAMBDA_MSE = 0.5
LAMBDA_MAE = 0.3
LAMBDA_COSINE = 0.2
COSINE_EPS = 1e-8

# Threshold settings
VAL_THRESHOLD_QUANTILE = 0.95
ADAPTIVE_ALPHA = 0.05
ADAPTIVE_BLOCK_SIZE = 1000
ADAPTIVE_MIN_BENIGN_FRAC = 0.25

DEMO_SAMPLES_PER_CLASS = 150
