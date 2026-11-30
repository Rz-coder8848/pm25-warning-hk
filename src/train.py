# -*- coding: utf-8 -*-
"""
训练与评估：基线、逻辑回归、随机森林、ExtraTrees、梯度提升。

时间切分：
  train 2019-01-01 ~ 2023-12-31
  val   2024-01-01 ~ 2024-12-31
  test  2025-01-01 ~ 2026-05-31
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def load_data():
    meta = json.loads((PROCESSED / "feature_meta.json").read_text(encoding="utf-8"))
    df = pd.read_csv(PROCESSED / "features.csv.gz", parse_dates=["date"])
    feats = meta["main_features"]
    parts = {k: df[df["split"] == k].copy() for k in ["train", "val", "test"]}
    return df, meta, parts, feats


def eval_probs(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n": int(len(y)),
        "positive_rate": round(float(np.mean(y)), 4),
    }


def tune_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best_idx = int(np.nanargmax(f1))
    f1_thr = float(thr[best_idx])
    # 召回率不低于 0.75 时，选择精确率最高的阈值
    mask = rec[:-1] >= 0.75
    if mask.any():
        idx = int(np.argmax(np.where(mask, prec[:-1], -1)))
        rec75_thr = float(thr[idx])
    else:
        rec75_thr = float(np.min(thr))
    return f1_thr, rec75_thr


def fit_logistic(Xtr, ytr, Xva, yva):
    best = None
    for C in [0.01, 0.1, 1.0]:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=C, class_weight="balanced",
                                       solver="liblinear", max_iter=2000,
                                       random_state=RANDOM_STATE)),
        ])
        pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xva)[:, 1]
        auc = average_precision_score(yva, p)
        print("  LR C=%.2f val PR-AUC=%.4f" % (C, auc))
        if best is None or auc > best[0]:
            best = (auc, pipe)
    return best[1], {"C": None}


def fit_forest(model_cls, Xtr, ytr, Xva, yva, name):
    best = None
    best_params = None
    for max_depth, min_leaf in [(12, 10), (None, 10), (None, 30)]:
        clf = model_cls(
            n_estimators=250, max_depth=max_depth, min_samples_leaf=min_leaf,
            max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE)
        t0 = time.time()
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xva)[:, 1]
        auc = average_precision_score(yva, p)
        print("  %s depth=%s leaf=%s val PR-AUC=%.4f (%.1fs)" %
              (name, max_depth, min_leaf, auc, time.time() - t0))
        if best is None or auc > best[0]:
            best = (auc, clf)
            best_params = {"max_depth": max_depth, "min_samples_leaf": min_leaf}
    best_params["n_estimators"] = 250
    return best[1], best_params


def fit_gbdt(Xtr, ytr, Xva, yva):
    n, n_pos = len(ytr), int(np.sum(ytr))
    w = np.where(ytr == 1, n / (2.0 * n_pos), n / (2.0 * (n - n_pos)))
    best = None
    best_params = None
    for n_est, depth in [(200, 3), (300, 2)]:
        clf = GradientBoostingClassifier(
            n_estimators=n_est, learning_rate=0.05, max_depth=depth,
            subsample=0.8, max_features="sqrt", random_state=RANDOM_STATE)
        t0 = time.time()
        clf.fit(Xtr, ytr, sample_weight=w)
        p = clf.predict_proba(Xva)[:, 1]
        auc = average_precision_score(yva, p)
        print("  GBDT n=%d depth=%d val PR-AUC=%.4f (%.1fs)" %
              (n_est, depth, auc, time.time() - t0))
        if best is None or auc > best[0]:
            best = (auc, clf)
            best_params = {"n_estimators": n_est, "max_depth": depth}
    return best[1], best_params


def main():
    t_start = time.time()
    df, meta, parts, feats = load_data()
    Xtr, ytr = parts["train"][feats].values.astype(float), parts["train"]["target"].values
    Xva, yva = parts["val"][feats].values.astype(float), parts["val"]["target"].values
    Xte, yte = parts["test"][feats].values.astype(float), parts["test"]["target"].values
    print("数据:", Xtr.shape, Xva.shape, Xte.shape)

    results = {"baselines": {}, "models": {}, "feature_groups": len(feats)}
    y_all = parts["val"]["target"].values
    p_neg = np.zeros(len(y_all))
    results["baselines"]["always_negative"] = {
        "val": eval_probs(y_all, p_neg, 0.5),
    }
    p_persist = (parts["val"]["pm25"].values > 25).astype(float)
    results["baselines"]["persistence"] = {
        "val": eval_probs(y_all, p_persist, 0.5),
    }
    p_persist_te = (parts["test"]["pm25"].values > 25).astype(float)
    results["baselines"]["persistence"]["test"] = eval_probs(
        yte, p_persist_te, 0.5)
    print("持续性基线 val PR-AUC=%.4f" %
          results["baselines"]["persistence"]["val"]["pr_auc"])

    candidates = {}

    print("训练 LogisticRegression ...")
    lr, _ = fit_logistic(Xtr, ytr, Xva, yva)
    candidates["LogisticRegression"] = lr

    print("训练 RandomForest ...")
    rf, rf_params = fit_forest(RandomForestClassifier, Xtr, ytr, Xva, yva, "RF")
    candidates["RandomForest"] = rf

    print("训练 ExtraTrees ...")
    et, et_params = fit_forest(ExtraTreesClassifier, Xtr, ytr, Xva, yva, "ET")
    candidates["ExtraTrees"] = et

    print("训练 GradientBoosting ...")
    gb, gb_params = fit_gbdt(Xtr, ytr, Xva, yva)
    candidates["GradientBoosting"] = gb

    # 验证集选择模型
    model_rows = []
    val_probs = {}
    for name, model in candidates.items():
        p = model.predict_proba(Xva)[:, 1]
        val_probs[name] = p
        m = eval_probs(yva, p, 0.5)
        model_rows.append(dict(model=name, split="val", **m))
        results["models"].setdefault(name, {})["val_at_0.5"] = m
        results["models"][name]["params"] = {
            "LogisticRegression": {},
            "RandomForest": rf_params,
            "ExtraTrees": et_params,
            "GradientBoosting": gb_params,
        }[name]

    best_name = max(results["models"], key=lambda k: results["models"][k]["val_at_0.5"]["pr_auc"])
    best_model = candidates[best_name]
    f1_thr, rec75_thr = tune_threshold(yva, val_probs[best_name])
    print("最佳模型:", best_name, "val PR-AUC=%.4f F1阈值=%.3f 召回75%%阈值=%.3f" %
          (results["models"][best_name]["val_at_0.5"]["pr_auc"], f1_thr, rec75_thr))

    results["selected_model"] = best_name
    results["thresholds"] = {"f1_optimal": round(f1_thr, 4),
                             "recall_ge_0.75": round(rec75_thr, 4)}

    # 所有模型在测试集上的评估（统一用各模型验证集 F1 阈值）
    for name, model in candidates.items():
        p_val = val_probs[name]
        p_te = model.predict_proba(Xte)[:, 1]
        thr_name, thr75 = tune_threshold(yva, p_val)
        m = eval_probs(yte, p_te, thr_name)
        m75 = eval_probs(yte, p_te, thr75)
        model_rows.append(dict(model=name, split="test", **m))
        results["models"][name]["test_f1_threshold"] = m
        results["models"][name]["test_recall75_threshold"] = m75
        results["models"][name]["thresholds"] = {
            "f1": round(float(thr_name), 4), "recall75": round(float(thr75), 4)}
        if name == best_name:
            pred_df = parts["test"][["date", "station", "target", "pm25", "pm25_next"]].copy()
            pred_df["prob"] = p_te
            pred_df["pred_f1_thr"] = (p_te >= thr_name).astype(int)
            pred_df.to_csv(MODELS / "predictions_test_best.csv", index=False,
                           encoding="utf-8-sig")
            val_df = parts["val"][["date", "station", "target", "pm25", "pm25_next"]].copy()
            val_df["prob"] = p_val
            val_df.to_csv(MODELS / "predictions_val_best.csv", index=False,
                          encoding="utf-8-sig")

    pd.DataFrame(model_rows).to_csv(MODELS / "model_comparison.csv", index=False,
                                    encoding="utf-8-sig")

    # 消融实验：观测 / +ERA5 / +NASA（全量）
    print("消融实验 ...")
    groups = meta["feature_groups"]
    ablation_sets = {
        "EPD_only": groups["obs"] + groups["calendar"] + groups["station"],
        "EPD_plus_ERA5": groups["obs"] + groups["era5"] + groups["calendar"] + groups["station"],
        "EPD_plus_ERA5_plus_NASA": groups["obs"] + groups["era5"] + groups["nasa"] +
                                   groups["calendar"] + groups["station"],
    }
    ablation_rows = []
    for set_name, cols in ablation_sets.items():
        clf = RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=10,
            max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE)
        clf.fit(parts["train"][cols].values.astype(float), ytr)
        pv = clf.predict_proba(parts["val"][cols].values.astype(float))[:, 1]
        pt = clf.predict_proba(parts["test"][cols].values.astype(float))[:, 1]
        thr, _ = tune_threshold(yva, pv)
        mv = eval_probs(yva, pv, thr)
        mt = eval_probs(yte, pt, thr)
        ablation_rows.append({
            "feature_set": set_name, "n_features": len(cols),
            "val_pr_auc": mv["pr_auc"], "val_f1": mv["f1"],
            "test_pr_auc": mt["pr_auc"], "test_f1": mt["f1"],
            "test_roc_auc": mt["roc_auc"], "threshold": round(float(thr), 4),
        })
        print("  %s: val PR-AUC=%.4f, test PR-AUC=%.4f, test F1=%.4f" %
              (set_name, mv["pr_auc"], mt["pr_auc"], mt["f1"]))
    pd.DataFrame(ablation_rows).to_csv(MODELS / "ablation.csv", index=False,
                                       encoding="utf-8-sig")
    results["ablation"] = ablation_rows

    # 特征重要性（优先使用随机森林）
    imp_model = candidates.get("RandomForest")
    if imp_model is not None and hasattr(imp_model, "feature_importances_"):
        imp = pd.DataFrame({"feature": feats,
                            "importance": imp_model.feature_importances_})
        imp = imp.sort_values("importance", ascending=False).head(40)
        imp.to_csv(MODELS / "feature_importance.csv", index=False,
                   encoding="utf-8-sig")

    joblib.dump({
        "model": best_model,
        "model_name": best_name,
        "features": feats,
        "threshold_f1": f1_thr,
        "threshold_recall75": rec75_thr,
        "meta": meta,
    }, MODELS / "best_model.joblib")

    (MODELS / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("完成，用时 %.1f 分钟" % ((time.time() - t_start) / 60))
    print(json.dumps({k: v["val_at_0.5"]["pr_auc"] for k, v in results["models"].items()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
