"""Tạo và đọc tập dữ liệu mô hình cùng cách chia mẫu."""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import CONFIG, DATASET, SEED
from .database import connect
from .features import build_features


def build_dataset() -> pd.DataFrame:
    """Đọc bảng modeling_dataset từ SQL rồi gắn cột split: train / test / oot / prod."""
    con = connect()
    data = pd.read_sql_query("SELECT * FROM modeling_dataset ORDER BY origination_date, listing_id", con)
    con.close()

    # Tách theo khách hàng: một người vay nhiều lần không được nằm ở cả train lẫn test
    dev = data.index[data["sample"] == "DEV"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=CONFIG["split"]["test_size"], random_state=SEED)
    train, _ = next(splitter.split(dev, groups=data.loc[dev, "customer_id"]))
    data["split"] = data["sample"].map({"DEV": "test", "OOT": "oot", "PROD": "prod"})
    data.loc[dev[train], "split"] = "train"

    data["quarter"] = pd.PeriodIndex(data["origination_date"], freq="Q").astype(str)
    data.to_parquet(DATASET, index=False)
    return data


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trả về (dữ liệu gốc kèm nhãn, bảng đặc trưng)."""
    data = pd.read_parquet(DATASET)
    return data, build_features(data)
