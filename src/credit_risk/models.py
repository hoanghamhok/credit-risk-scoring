"""Các mô hình học máy thách thức scorecard: Random Forest, XGBoost, LightGBM."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from xgboost import XGBClassifier

from .config import CONFIG, SEED
from .features import CATEGORICAL, MODEL_FEATURES

# Cùng tập biến ứng viên với scorecard đang dùng: so sánh mới công bằng, và mô hình học máy
# cũng không được dựa vào biến mà nguồn dữ liệu đã bị đứt.
_EXCLUDED = CONFIG["scorecard"]["versions"][CONFIG["scorecard"]["champion"]]
CANDIDATES = [name for name in MODEL_FEATURES if name not in _EXCLUDED]


def encode(X: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Biến số giữ nguyên (cả ba mô hình tự xử lý ô trống), biến phân loại đổi thành cột 0/1.
    Truyền `columns` lúc chấm điểm để cột luôn khớp với lúc huấn luyện."""
    encoded = pd.get_dummies(X[CANDIDATES], columns=CATEGORICAL, prefix_sep="=", dtype=float)
    return encoded if columns is None else encoded.reindex(columns=columns, fill_value=0.0)


# Không dùng class_weight hay SMOTE: chúng không cải thiện khả năng xếp hạng
# nhưng làm PD bị thổi phồng, không còn dùng được để tính tổn thất.
SEARCH = {
    "Random Forest": (
        RandomForestClassifier(n_estimators=200, max_samples=0.5, random_state=SEED),
        {"max_depth": [6, 8, 10], "min_samples_leaf": [10, 20, 40], "max_features": [0.2, "sqrt"]},
        6,
    ),
    "XGBoost": (
        XGBClassifier(objective="binary:logistic", tree_method="hist", random_state=SEED),
        {"n_estimators": [200, 350, 500], "learning_rate": [0.02, 0.03, 0.05], "max_depth": [2, 3, 4],
         "min_child_weight": [5, 10, 20], "subsample": [0.7, 0.85], "colsample_bytree": [0.3, 0.5, 0.7],
         "reg_lambda": [1, 5, 20]},
        20,
    ),
    "LightGBM": (
        LGBMClassifier(objective="binary", subsample_freq=1, random_state=SEED, verbose=-1),
        {"n_estimators": [200, 350, 500], "learning_rate": [0.02, 0.03, 0.05], "num_leaves": [6, 10, 16],
         "min_child_samples": [50, 100, 200], "subsample": [0.7, 0.85], "colsample_bytree": [0.3, 0.5, 0.7],
         "reg_lambda": [1, 5, 20]},
        20,
    ),
}


def tune(name: str, X: pd.DataFrame, y, groups) -> RandomizedSearchCV:
    """Dò tham số bằng kiểm định chéo 4 phần trên tập train; mỗi khách chỉ nằm trong một phần."""
    model, grid, n_iter = SEARCH[name]
    search = RandomizedSearchCV(
        model.set_params(n_jobs=1), grid, n_iter=n_iter, scoring="roc_auc", n_jobs=6, random_state=SEED,
        cv=StratifiedGroupKFold(4, shuffle=True, random_state=SEED))
    return search.fit(X, np.asarray(y), groups=np.asarray(groups))
