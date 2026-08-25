from pydantic import BaseModel
from typing import List, Optional, Dict
from datetime import datetime

# ==================== AUTH ====================

class UserCreate(BaseModel):
    email: str
    username: str
    password: str

class UserLogin(BaseModel):
    username: str
    password: str

class UserResponse(BaseModel):
    id: int
    email: str
    username: str

    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str

# ==================== DATASETS ====================

class ColumnInfo(BaseModel):
    name: str
    dtype: str          # Numerica | Categorica | Fecha/Hora
    missing: int
    unique: int

class UploadProfile(BaseModel):
    file_id: str
    filename: str
    rows: int
    columns: int
    missing_total: int
    columns_info: List[ColumnInfo]
    suggested_target: str

class PreprocessConfig(BaseModel):
    target_column: str
    missing_strategy: str = "median"   # drop | median | mean | mode
    scale: bool = True
    test_size: float = 0.2
    max_train_samples: int = 1500      # tope para que cvxpy sea tratable

class FeatureScore(BaseModel):
    feature: str
    score: float

class PreprocessResult(BaseModel):
    target_column: str
    classes: List[str]
    class_distribution: Dict[str, int]
    features: List[str]
    feature_ranking: List[FeatureScore]
    total_rows: int
    train_rows: int
    test_rows: int
    missing_handled: int
    dropped_rows: int

class DatasetStats(BaseModel):
    rows: int
    columns: int
    features: List[str]
    missing_values: int
    feature_types: List[dict]

# ==================== ENTRENAMIENTO ====================

class TrainConfig(BaseModel):
    algorithm: str = "SKLEARN"         # SKLEARN | SVM1 | SVM2 | SVM3 | SVM4 | SVM5
    variant: Optional[str] = None      # ww | cs  (solo SVM3)
    kernel: str = "lin"                # lin | rbf | poly  (SVM1) | rbf|linear|poly|sigmoid (SKLEARN)
    sigma2: float = 1.0                # ancho de banda RBF (SVM1/SVM2)
    degree: int = 2                    # grado poly (SVM1)
    C: float = 1.0                     # SVM1 / SVM3 / SKLEARN
    gamma: str = "scale"               # SKLEARN
    c1: float = 0.1                    # SVM2 / SVM4 / SVM5
    c2: float = 0.1
    c3: float = 0.1
    c4: float = 0.1
    epsilon: float = 0.1               # SVM4
    features: List[str] = []

class SVMConfig(BaseModel):
    """Compatibilidad con la version anterior."""
    kernel: str = "rbf"
    C: float = 1.0
    gamma: str = "scale"
    features: List[str] = []

class SVMExecution(BaseModel):
    id: str
    date: str
    model: str
    algorithm: Optional[str] = None
    variant: Optional[str] = None
    kernel: str
    c: float
    gamma: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    balanced_acc: Optional[float] = None
    iterations: int
    train_time: Optional[float] = None
    status: str
    roc_auc: Optional[float] = None
    confusion_matrix: Optional[List[List[int]]] = None

class ExportResult(BaseModel):
    content: str
