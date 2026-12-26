"""Các bước của dự án theo đúng thứ tự. Chạy bằng run_pipeline.py."""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_curve

from . import business, database, evaluation, models, monitoring, plots, segmentation
from .config import CONFIG, DATASET, FIGURE_DIR, MODEL_DIR, SEED, TABLE_DIR
from .features import LABELS
from .dataset import build_dataset, load_dataset
from .scorecard import Scorecard, select_features
from .woe import WoEBinner

CHAMPION = f"Scorecard {CONFIG['scorecard']['champion']}"
PLATFORM = "Mô hình của nền tảng"


def save_table(df: pd.DataFrame, name: str) -> None:
    df.to_csv(TABLE_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")  # -sig để Excel đọc đúng tiếng Việt


def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLE_DIR / f"{name}.csv", encoding="utf-8-sig")


def save_predictions(step: str, columns: dict) -> None:
    """Kết quả ở mức từng khoản vay nằm trong data/ (không công bố), mỗi bước một file."""
    pd.DataFrame({name: np.asarray(values) for name, values in columns.items()}).to_parquet(
        DATASET.with_name(f"pred_{step}.parquet"), index=False)


def load_predictions(*steps: str) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(DATASET.with_name(f"pred_{step}.parquet")) for step in steps], axis=1)


def challenger() -> str:
    """Mô hình học máy tốt nhất, chọn theo AUC kiểm định chéo trên train (không nhìn vào tập OOT)."""
    tuning = read_table("ml_tuning")
    return tuning.loc[tuning["cv_auc"].idxmax(), "model"]


# ---------------------------------------------------------------- 1. Dữ liệu
def step_database() -> None:
    """Tải CSV, nạp SQLite, kiểm tra chất lượng và phân tích danh mục bằng SQL."""
    database.download_raw()
    database.build_database()
    con = database.connect()
    checks = database.run_named_queries(con, "04_quality_checks.sql")
    quality = pd.DataFrame({"check": list(checks), "n_rows": [int(df.iloc[0, 0]) for df in checks.values()]})
    save_table(quality, "sql_kiem_tra_chat_luong")
    for script in ("05_portfolio_analysis.sql", "06_vintage.sql", "07_monitoring_root_cause.sql"):
        for name, df in database.run_named_queries(con, script).items():
            save_table(df, f"sql_{name}")
    con.close()

    must_be_zero = ["khoan_vay_khong_co_ho_so", "khoan_xau_thieu_ngay_dong", "lay_tin_dung_sau_giai_ngan"]
    broken = quality[quality["check"].isin(must_be_zero) & (quality["n_rows"] > 0)]
    if len(broken):
        raise ValueError(f"Dữ liệu không đạt kiểm tra bắt buộc:\n{broken}")
    print(quality.to_string(index=False))


def step_dataset() -> None:
    """Tạo tập mô hình và chia train / test / OOT / prod."""
    data = build_dataset()
    summary = data.groupby("split").agg(
        n_loans=("is_bad", "size"), n_bad=("is_bad", "sum"), bad_rate=("is_bad", "mean"),
        first=("origination_date", "min"), last=("origination_date", "max")).loc[["train", "test", "oot", "prod"]]
    summary.loc["prod", ["n_bad", "bad_rate"]] = np.nan   # chưa đủ 12 tháng nên chưa kết luận được
    save_table(summary.reset_index(), "sample_split")
    print(summary.round(4).to_string())


# ---------------------------------------------------------------- 2. Scorecard
def step_scorecard() -> None:
    """Xây từng phiên bản scorecard trên tập train."""
    data, X = load_dataset()
    train = data["split"] == "train"
    y = data["is_bad"]
    predictions = {}
    for version, excluded in CONFIG["scorecard"]["versions"].items():
        candidates = X.drop(columns=excluded)
        binner = WoEBinner(**CONFIG["woe"]).fit(candidates[train], y[train])
        features, log = select_features(candidates[train], y[train], binner)
        card = Scorecard(binner, features).fit(candidates[train], y[train])
        joblib.dump(card, MODEL_DIR / f"scorecard_{version}.joblib")

        save_table(log, f"scorecard_{version}_selection")
        save_table(card.summary, f"scorecard_{version}_coefficients")
        save_table(card.points, f"scorecard_{version}_points")
        score, pd_hat = card.score(X), card.predict_pd(X)
        predictions |= {f"score_{version}": score, f"Scorecard {version}": pd_hat}
        print(f"Scorecard {version}: {len(features)} biến, "
              + ", ".join(f"AUC {s} {evaluation.performance(y[m], pd_hat[m])['auc']:.4f}"
                          for s, m in _splits(data).items()))
    save_predictions("scorecard", predictions)

    # Bảng hạng rủi ro của bản đang dùng
    grade = business.assign_grade(predictions[f"score_{CONFIG['scorecard']['champion']}"])
    champion_pd = predictions[CHAMPION]
    rows = []
    for split, mask in _splits(data).items():
        t = pd.DataFrame({"grade": grade[mask], "bad": y[mask], "pd": champion_pd[mask]}).groupby("grade")
        table = t.agg(n_loans=("bad", "size"), bad_rate=("bad", "mean"), mean_pd=("pd", "mean")).reset_index()
        rows.append(table.assign(split=split, share=table["n_loans"] / mask.sum()))
    save_table(pd.concat(rows), "grades")


def _splits(data: pd.DataFrame) -> dict[str, pd.Series]:
    return {name: data["split"] == name for name in ("train", "test", "oot")}


# ---------------------------------------------------------------- 3. Học máy và so sánh
def step_models() -> None:
    """Dò tham số Random Forest, XGBoost, LightGBM rồi so với scorecard và với mô hình của nền tảng."""
    data, X = load_dataset()
    train, y = data["split"] == "train", data["is_bad"]
    encoded = models.encode(X)
    predictions, tuning = {}, []
    for name in models.SEARCH:
        search = models.tune(name, encoded[train], y[train], data.loc[train, "customer_id"])
        predictions[name] = search.best_estimator_.predict_proba(encoded)[:, 1]
        tuning.append({"model": name, "cv_auc": search.best_score_, "params": json.dumps(search.best_params_)})
        joblib.dump({"model": search.best_estimator_, "columns": list(encoded.columns)},
                    MODEL_DIR / f"{name.lower().replace(' ', '_')}.joblib")
        print(f"{name}: AUC kiểm định chéo {search.best_score_:.4f}")
    save_table(pd.DataFrame(tuning), "ml_tuning")
    save_predictions("models", predictions)
    _compare_models(data)
    _explain_challenger(data, encoded)


def _compare_models(data: pd.DataFrame) -> None:
    pred = load_predictions("scorecard", "models")
    risks = {name: pred[name] for name in [*(f"Scorecard {v}" for v in CONFIG["scorecard"]["versions"]), *models.SEARCH]}
    risks[PLATFORM] = data["platform_est_loss"]
    y, rows, roc = data["is_bad"], [], []

    for name, risk in risks.items():
        for split, mask in _splits(data).items():
            ok = mask & risk.notna()
            row = {"model": name, "split": split, **evaluation.performance(y[ok], risk[ok])}
            row["auc_low"], row["auc_high"] = evaluation.bootstrap_auc_ci(y[ok], risk[ok], seed=SEED)
            if name == PLATFORM:       # est_loss là tỷ lệ tổn thất, không phải PD
                row |= {"brier": np.nan, "mean_pd": np.nan}
            rows.append(row)
            if split == "oot":
                fpr, tpr, _ = roc_curve(y[ok], risk[ok])
                grid = np.linspace(0, 1, 101)
                roc.append(pd.DataFrame({"model": name, "fpr": grid, "tpr": np.interp(grid, fpr, tpr)}))
    comparison = pd.DataFrame(rows)
    save_table(comparison, "model_comparison")
    save_table(pd.concat(roc), "roc_curves")

    # DeLong trên cùng tập khách OOT
    oot = (data["split"] == "oot") & risks[PLATFORM].notna()
    best_ml, tests = challenger(), []
    for a, b in [(CHAMPION, PLATFORM), (best_ml, PLATFORM), (best_ml, CHAMPION), ("Scorecard v2", "Scorecard v1")]:
        diff, pvalue = evaluation.delong_test(y[oot], risks[a][oot], risks[b][oot])
        tests.append({"model_a": a, "model_b": b, "auc_diff": diff, "p_value": pvalue})
    save_table(pd.DataFrame(tests), "delong_tests")

    oot = data["split"] == "oot"
    bands = []
    for name in (CHAMPION, best_ml):
        bands.append(evaluation.risk_bands(y[oot], risks[name][oot]).assign(model=name))
    save_table(pd.concat(bands), "risk_bands_oot")
    print(comparison[comparison["split"] == "oot"][["model", "auc", "auc_low", "auc_high", "gini", "ks", "brier"]].round(4).to_string(index=False))


def _explain_challenger(data: pd.DataFrame, encoded: pd.DataFrame) -> None:
    """Mức ảnh hưởng SHAP của từng biến gốc (cộng các cột 0/1 của cùng một biến phân loại)."""
    bundle = joblib.load(MODEL_DIR / f"{challenger().lower().replace(' ', '_')}.joblib")
    sample = encoded[data["split"] == "oot"].sample(4000, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")       # shap nhắc về thay đổi định dạng của LightGBM, không ảnh hưởng kết quả
        values = shap.TreeExplainer(bundle["model"]).shap_values(sample)
    values = values[..., 1] if np.ndim(values) == 3 else values        # Random Forest trả về cả hai lớp
    by_feature = pd.DataFrame(values, columns=[c.split("=")[0] for c in sample.columns]).T.groupby(level=0).sum().T
    table = by_feature.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").rename_axis("feature").reset_index()
    save_table(table.assign(label=table["feature"].map(LABELS)), "ml_importance")


# ---------------------------------------------------------------- 4. Quyết định kinh doanh
def step_business() -> None:
    """Chọn mức cắt trên tập phát triển, báo cáo kết quả trên tập OOT."""
    data, _ = load_dataset()
    pred = load_predictions("scorecard", "models")
    score = pred[f"score_{CONFIG['scorecard']['champion']}"]
    dev, oot = data["split"].isin(["train", "test"]), data["split"] == "oot"
    cutoffs = range(440, 701, 10)
    reject_below = min(CONFIG["scorecard"]["grades"].values())      # dưới mức này là hạng E, bị từ chối

    curves, summary = [], []
    for rate in (0.0, 0.05, 0.10, 0.15):
        dev_table = business.cutoff_table(data[dev], score[dev], cutoffs, rate)
        oot_table = business.cutoff_table(data[oot], score[oot], cutoffs, rate).assign(cost_of_funds=rate)
        curves.append(oot_table)
        policy = oot_table.set_index("cutoff").loc[reject_below]
        summary.append({"cost_of_funds": rate, "best_cutoff_dev": int(dev_table.loc[dev_table["economic_profit"].idxmax(), "cutoff"]),
                        "profit_approve_all": oot_table["economic_profit"].iloc[0], "profit_with_policy": policy["economic_profit"]})
    save_table(pd.concat(curves), "cutoff_oot")
    save_table(pd.DataFrame(summary), "cutoff_summary")
    print(f"Chính sách từ chối dưới {reject_below} điểm trên tập OOT: duyệt {policy['approval_rate']:.1%}, "
          f"tỷ lệ xấu {data.loc[oot, 'is_bad'].mean():.2%} -> {policy['bad_rate']:.2%}, tránh {policy['bad_avoided']:.1%} số khoản xấu")

    known = oot & data["platform_est_loss"].notna()
    risks = {CHAMPION: pred[CHAMPION][known], challenger(): pred[challenger()][known],
             PLATFORM: data.loc[known, "platform_est_loss"]}
    same_approval = business.bad_rate_at_approval(data.loc[known, "is_bad"], risks, (0.9, 0.8, 0.7, 0.6, 0.5))
    save_table(same_approval, "bad_rate_at_approval")

    frame = data[oot].assign(profit=business.economic_profit(data[oot], CONFIG["business"]["cost_of_funds"]),
                             grade=business.assign_grade(score[oot]))
    by_grade = frame.groupby("grade").agg(
        n_loans=("is_bad", "size"), bad_rate=("is_bad", "mean"), avg_rate=("borrower_rate", "mean"),
        disbursed=("loan_amount", "sum"), cash_profit=("profit_to_date", "sum"), economic_profit=("profit", "sum")).reset_index()
    by_grade["cash_return"] = by_grade["cash_profit"] / by_grade["disbursed"]
    by_grade["economic_return"] = by_grade["economic_profit"] / by_grade["disbursed"]
    save_table(by_grade, "profit_by_grade")
    print(pd.DataFrame(summary).round(2).to_string(index=False))
    print(by_grade.round(4).to_string(index=False))
    print(same_approval.pivot(index="approval_rate", columns="model", values="bad_rate").round(4).to_string())


# ---------------------------------------------------------------- 5. Phân khúc
def step_segments() -> None:
    """Phân khúc trên lần vay gần nhất của mỗi khách, rồi mô tả trên mọi khoản vay."""
    data, X = load_dataset()
    X = X.assign(prior_loans=data["prior_loans"])
    latest = data.groupby("customer_id").tail(1).index      # dữ liệu đã xếp theo ngày giải ngân
    save_table(segmentation.compare_k(X.loc[latest]), "segment_k_selection")

    segmenter = segmentation.CustomerSegmenter(CONFIG["segmentation"]["n_segments"]).fit(X.loc[latest])
    joblib.dump(segmenter, MODEL_DIR / "segmenter.joblib")
    segment = segmenter.predict(X)
    save_predictions("segments", {"segment": segment})

    # Tỷ lệ xấu phải tính trên MỌI khoản vay đủ 12 tháng. Nếu chỉ tính trên lần vay cuối thì bị
    # thiên lệch sống sót: khách vỡ nợ không quay lại nên lần cuối của họ luôn là khoản xấu.
    matured = data["split"] != "prod"
    frame = X.assign(segment=segment, loan_amount=data["loan_amount"], borrower_rate=data["borrower_rate"],
                     homeowner=X["is_homeowner"] == "Có")
    profile = frame.groupby("segment").agg(
        n_loans=("loan_amount", "size"), monthly_income=("monthly_income", "median"), credit_score=("credit_score", "median"),
        credit_age_years=("credit_age_months", lambda s: s.median() / 12), open_lines=("open_lines", "median"),
        bankcard_utilization=("bankcard_utilization", "median"), delinquencies_7y=("delinquencies_7y", "median"),
        prior_loans=("prior_loans", "mean"), homeowner=("homeowner", "mean"), loan_amount=("loan_amount", "median"),
        borrower_rate=("borrower_rate", "mean"))
    profile["share"] = profile["n_loans"] / len(frame)
    profile["bad_rate"] = data.loc[matured, "is_bad"].groupby(segment[matured]).mean()
    profile["n_matured"] = segment[matured].value_counts()
    profile = profile.sort_values("bad_rate").reset_index()
    save_table(profile, "segment_profile")

    year = data["origination_date"].str[:4]
    trend = pd.crosstab(year, segment, normalize="index").rename_axis("year").reset_index().melt(
        "year", var_name="segment", value_name="share")
    save_table(trend, "segment_trend")
    print(read_table("segment_k_selection").round(3).to_string(index=False))
    print(profile.round(3).to_string(index=False))


# ---------------------------------------------------------------- 6. Giám sát
def step_monitoring() -> None:
    """Theo dõi từng quý sau thời kỳ phát triển cho cả hai phiên bản scorecard."""
    data, X = load_dataset()
    health, drift, alerts = [], [], []
    for version in CONFIG["scorecard"]["versions"]:
        card = joblib.load(MODEL_DIR / f"scorecard_{version}.joblib")
        h, d = monitoring.monitor(card, data, X)
        health.append(h.assign(version=version))
        drift.append(d.assign(version=version))
        alerts.append(monitoring.find_alerts(h, d).assign(version=version))
    health, drift, alerts = (pd.concat(t, ignore_index=True) for t in (health, drift, alerts))
    save_table(health, "monitoring_health")
    save_table(drift, "monitoring_drift")
    save_table(alerts, "monitoring_alerts")
    print(health.round(3).to_string(index=False))
    print(alerts.round(3).to_string(index=False))


# ---------------------------------------------------------------- 7. Biểu đồ
def step_figures() -> None:
    """Vẽ lại mọi biểu đồ từ các bảng kết quả."""
    version, rule = CONFIG["scorecard"]["champion"], CONFIG["monitoring"]
    comparison, health = read_table("model_comparison"), read_table("monitoring_health")
    data, pred = pd.read_parquet(DATASET, columns=["split", "is_bad"]), load_predictions("scorecard")
    oot = data["split"] == "oot"
    average = data.loc[data["split"] == "train", "is_bad"].mean()
    figures = {
        "01_danh_muc": plots.portfolio(read_table("sql_quy_mo_theo_quy")),
        "02_vintage": plots.vintage(read_table("sql_vintage_theo_nam"), CONFIG["target"]["performance_months"]),
        "03_iv": plots.iv_ranking(read_table(f"scorecard_{version}_selection")),
        "04_ty_le_xau_theo_nhom": plots.bad_rate_by_bin(read_table(f"scorecard_{version}_points"), average),
        "05_phan_phoi_diem": plots.score_distribution(pred.loc[oot, f"score_{version}"], data.loc[oot, "is_bad"]),
        "06_hang_rui_ro": plots.grades(read_table("grades")),
        "07_roc": plots.roc(read_table("roc_curves"), comparison, [CHAMPION, challenger(), PLATFORM]),
        "08_so_sanh_auc": plots.auc_comparison(comparison),
        "09_hieu_chuan": plots.calibration(read_table("risk_bands_oot")),
        "10_shap": plots.importance(read_table("ml_importance")),
        "11_muc_cat": plots.cutoff(read_table("cutoff_oot"), min(CONFIG["scorecard"]["grades"].values()),
                                   CONFIG["business"]["cost_of_funds"]),
        "12_phan_khuc": plots.segments(read_table("segment_profile")),
        "13_psi": plots.psi_by_quarter(health, rule["psi_warning"], rule["psi_alert"]),
        "14_nguon_du_lieu_dut": plots.field_outage(read_table("sql_ty_le_co_du_lieu_theo_thang")),
        "15_psi_tung_bien": plots.drift_heatmap(read_table("monitoring_drift"), "v1"),
    }
    for name, figure in figures.items():
        figure.savefig(FIGURE_DIR / f"{name}.png")
        plots.plt.close(figure)
    print(f"Đã lưu {len(figures)} biểu đồ vào {FIGURE_DIR}")


STEPS = {
    "database": step_database, "dataset": step_dataset, "scorecard": step_scorecard, "models": step_models,
    "business": step_business, "segments": step_segments, "monitoring": step_monitoring, "figures": step_figures,
}
