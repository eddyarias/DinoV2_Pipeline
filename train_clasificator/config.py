# ----------------
# Dataset / IO
# ----------------
# Ruta raíz del dataset (ajusta según tu entorno)
# ../../datasets/data_local/
# ../../../Desarrollo/clasificador_PER12356/test
# ../../Datasets/data_clasificadorTipoLadoDocumento/data_augmented/train/
# ../fakeid_2.2/mex_daset_direc/

# Si USE_LIST_FILES es True se ignora la exploración por carpetas y en su lugar
USE_LIST_FILES = True

#Explorar carpetas
DATASET_DIR = "balanced" # Directorio raiz que contiene subcarpetas por clase

#Explorar archivos de lista
LIST_FILES_DIR = "lists/local/balanced/"  # Directorio que contiene train.txt, validation.txt, test.txt

IMG_SIZE = (448, 448)  # tamaño de imagen para red (ancho, alto)
NUM_CLASSES = 5
BATCH_SIZE = 8
SEED = 202508
DEVICE = "cuda"  # opciones: 'auto', 'cpu', 'cuda'
PRELOAD_CHECKPOINT = "outputs_2/best_model.pth"  # ruta a checkpoint para continuar entrenamiento, o None

# ----------------
# Data split / sampling
# ----------------
# None = usar todas las imágenes disponibles por clase
MAX_IMAGES_PER_CLASS = 30000

# Proporciones para split train/val/test (si no se usan archivos de lista)
TEST_SIZE = 0.1  # proporción total para val+test (primera partición)
VAL_SIZE_IN_TEMP = 0.10  # proporción de 'temp' que será validación (resto será test)
UPSAMPLE_TRAIN = True  # Activa oversampling/SMOTE (simple replicación fallback)

# Proporciones para listas: test y val serán 15% del tamaño de train
TEST_LIST_SIZE = 0.15
VAL_LIST_SIZE = 0.15

# ----------------
# Model / backbone
# ----------------
# Opciones: "ResNet50", "EfficientNetB0", "DenseNet121", "MobileNetV2", "InceptionV3", "DINOv2"
BASE_MODEL = "DINOv2"
BASE_TRAINABLE = True

# Configuración específica para DINOv2
DINO_MODEL_NAME = "dinov2_vits14_reg_lc"  # backbone de DINOv2 via torch.hub
DINO_IMAGE_SIZE = 448  # tamaño de entrada para DINOv2 (preprocesamiento)

# Regularización / head sizes
TOP_L2 = 1e-3
SPATIAL_DROPOUT = 0.2
DENSE1_UNITS = 512
DENSE1_DROPOUT = 0.55
DENSE2_UNITS = 256
DENSE2_DROPOUT = 0.4

# ----------------
# Training hyperparams
# ----------------
EPOCHS = 5
LEARNING_RATE = 1e-4
VERBOSE_LOAD = True
TRAIN_VERBOSE = True

# ----------------
# Siamese / metric learning options
# ----------------
SIAMESE = True  # If True train using a siamese/metric-learning head instead of classifier
SIAMESE_EMBED_DIM = 384  
SIAMESE_LOSS = "triplet"  # "contrastive" or "triplet"
CONTRASTIVE_MARGIN = 1.0
TRIPLET_MARGIN = 0.3
EMBEDDING_NORMALIZE = True 

# ----------------
# Callbacks / early stopping
# ----------------
USE_EARLY_STOPPING = True
ES_PATIENCE = 12

# ----------------
# Optimization / performance
# ----------------
# Learning-rate scheduler (ReduceLROnPlateau ayuda cuando la métrica se estanca)
LR_SCHEDULER = "ReduceLROnPlateau"  # options: None, "ReduceLROnPlateau"
LR_PATIENCE = 3
LR_FACTOR = 0.5
LR_MIN = 1e-8

# Auto-batch / preallocation
AUTO_FIND_MAX_BATCH = False  # Desactivado para evitar OOM durante búsqueda
AUTO_BATCH_START = BATCH_SIZE
AUTO_BATCH_CAP = None
FORCE_PREALLOCATE = False

# Gradients accumulation para simular batches mayores sin OOM
USE_GRADIENT_ACCUMULATION = False
GRADIENT_ACCUMULATION_STEPS = 2  # efectivo: BATCH_SIZE * steps = 128

# ----------------
# Outputs / checkpoints
# ----------------
OUTPUT_DIR = "outputs"
CHECKPOINT_PATH = "outputs/best_model.pth"
USE_MODEL_CHECKPOINT = True

# Visualización: matrices de confusión
CM_CELL_SIZE_INCH = 0.8
CM_MIN_FIGSIZE = 8
CM_DPI = 300
CM_MAX_FIGSIZE = 8000
CM_MAX_CLASSES_WITH_TEXT = 8000

# ----------------
# Visualización 
# ----------------
MAX_SAMPLES = 100000
RANDOM_STATE = 42
PERPLEXITY = 15
INTERACTIVE = 'plotly'