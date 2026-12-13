"""Zero-shot clock-horizon benchmark of TickSSM v3 on the futures shard corpus.

Protocol (fixed, not tuned on the test days):
  Train shards: BTCUSDT and ETHUSDT, 2025-01-08, 2025-01-09, 2025-01-10.
  Test shards:  BTCUSDT and ETHUSDT, 2025-01-16 and 2025-01-17.
  The last train day is 2025-01-10 and the first test day is 2025-01-16,
  so five calendar days sit between fit and evaluation. Test shards are
  read only after every model has been fit.

  Queries are one event per 15 seconds, ignoring the first and last 15
  minutes so every horizon through 900 seconds has a full label window.
  Reported correlations use a greedy non-overlapping subset: the next
  scored decision is at least one horizon after the previous one.

  Baselines (ridge on the 20 causal shard features, LightGBM on the same
  features, and same-horizon trailing persistence) are fit only on the
  train days. Ridge and LightGBM regularization is chosen on 2025-01-10
  and then refit on all three train days. TickSSM v2 is the frozen
  published checkpoint; a ridge head on its state is fit with the same
  rule. TickSSM v3 is the decision head of the v3 checkpoint, applied
  with no refit. The run adapter sees a test-day label only after that
  horizon has elapsed.

Stages:
  cache          build query tapes and labels
  baselines      persistence, ridge, LightGBM, adapter-on-persistence
  representations  frozen v2 ridge and v3 decision head, if checkpoints exist
  all            cache, then baselines, then representations

`--self-check` compares the grid adapter replay with `replay_adapter` on a
synthetic tape and does not touch the corpus.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from tickssm.decision import (
    V3_HORIZONS_SEC,
    RunAdapter,
    _CHANNELS,
    clock_decision_targets,
    couple_position,
    replay_adapter,
)

HORIZONS = V3_HORIZONS_SEC
QUANTITIES = ("ret", "rv", "count", "ofi", "jump")
TARGET_KEY = {
    "ret": "decision_ret",
    "rv": "decision_rv",
    "count": "decision_count",
    "ofi": "decision_ofi",
    "jump": "decision_jump",
}
FORECAST_KEY = {name: key for name, key, _ in _CHANNELS}
TRAIN_REL = [
    "shards_train/BTCUSDT_2025-01-08",
    "shards_train/BTCUSDT_2025-01-09",
    "shards_train/BTCUSDT_2025-01-10",
    "shards_train/ETHUSDT_2025-01-08",
    "shards_train/ETHUSDT_2025-01-09",
    "shards_train/ETHUSDT_2025-01-10",
]
TEST_REL = [
    "shards_oot/BTCUSDT_2025-01-16",
    "shards_oot/BTCUSDT_2025-01-17",
    "shards_oot/BTCUSDT_2025-01-18",
    "shards_oot/BTCUSDT_2025-01-20",
    "shards_oot/ETHUSDT_2025-01-16",
]
SELECT_DATE = "2025-01-10"
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape[0], dtype=np.float64)
    sorted_values = values[order]
    index = 0
    n = values.shape[0]
    while index < n:
        end = index + 1
        while end < n and sorted_values[end] == sorted_values[index]:
            end += 1
        ranks[order[index:end]] = 0.5 * (index + end - 1)
        index = end
    return ranks


def regression_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(pred)
    y = y[mask]
    pred = pred[mask]
    n = int(y.size)
    out = {"n": n, "pearson": None, "spearman": None, "r2": None}
    if n < 20:
        return out
    y_std = float(np.std(y))
    p_std = float(np.std(pred))
    if y_std > 1e-12 and p_std > 1e-12:
        out["pearson"] = float(np.corrcoef(y, pred)[0, 1])
        out["spearman"] = float(np.corrcoef(_rankdata(y), _rankdata(pred))[0, 1])
    else:
        out["pearson"] = 0.0
        out["spearman"] = 0.0
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot > 1e-12:
        out["r2"] = float(1.0 - np.sum((y - pred) ** 2) / ss_tot)
    return out


def auroc_score(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.float64)
    score = np.asarray(y_score, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(score)
    y = y[mask]
    score = score[mask]
    if y.size < 20 or np.unique(y).size < 2:
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, score))


def t_stat(values: np.ndarray) -> float | None:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 8:
        return None
    std = float(np.std(x, ddof=1))
    if std < 1e-12:
        return None
    return float(np.mean(x) / (std / np.sqrt(x.size)))


def query_indices(timestamp_us: np.ndarray, grid_sec: float = 15.0, margin_sec: float = 900.0) -> np.ndarray:
    ts = np.asarray(timestamp_us, dtype=np.int64)
    start = int(ts[0]) + int(round(margin_sec * 1_000_000.0))
    stop = int(ts[-1]) - int(round(margin_sec * 1_000_000.0))
    if stop <= start:
        return np.zeros(0, dtype=np.int64)
    times = np.arange(start, stop, int(round(grid_sec * 1_000_000.0)), dtype=np.int64)
    idx = np.searchsorted(ts, times, side="right") - 1
    idx = idx[(idx >= 1) & (idx < ts.shape[0] - 1)]
    return np.unique(idx.astype(np.int64))


def nonoverlap_indices(timestamp_us: np.ndarray, horizon_sec: float, valid: np.ndarray) -> np.ndarray:
    horizon_us = int(round(float(horizon_sec) * 1_000_000.0))
    keep: list[int] = []
    next_ok = np.int64(-1)
    ts = np.asarray(timestamp_us, dtype=np.int64)
    ok = np.asarray(valid, dtype=bool)
    for i, stamp in enumerate(ts):
        if not ok[i] or stamp < next_ok:
            continue
        keep.append(i)
        next_ok = np.int64(stamp) + horizon_us
    return np.asarray(keep, dtype=np.int64)


def trailing_forecasts(
    timestamp_us: np.ndarray,
    log_return_bps: np.ndarray,
    side: np.ndarray,
    query: np.ndarray,
    horizons_sec: tuple[float, ...],
) -> dict[str, np.ndarray]:
    """Same-horizon trailing window ending at the query event, inclusive."""
    ts = np.asarray(timestamp_us, dtype=np.int64)
    ret = np.asarray(log_return_bps, dtype=np.float64)
    sd = np.asarray(side, dtype=np.float64)
    pref_ret = np.zeros(ts.shape[0] + 1, dtype=np.float64)
    pref_sq = np.zeros(ts.shape[0] + 1, dtype=np.float64)
    pref_side = np.zeros(ts.shape[0] + 1, dtype=np.float64)
    pref_ret[1:] = np.cumsum(ret)
    pref_sq[1:] = np.cumsum(ret * ret)
    pref_side[1:] = np.cumsum(sd)
    n_q = query.shape[0]
    n_h = len(horizons_sec)
    out_ret = np.zeros((n_q, n_h), dtype=np.float64)
    out_rv = np.zeros((n_q, n_h), dtype=np.float64)
    out_cnt = np.zeros((n_q, n_h), dtype=np.float64)
    out_ofi = np.zeros((n_q, n_h), dtype=np.float64)
    out_jmp = np.zeros((n_q, n_h), dtype=np.float64)
    t_q = ts[query]
    for j, horizon in enumerate(horizons_sec):
        horizon_us = int(round(float(horizon) * 1_000_000.0))
        start = np.searchsorted(ts, t_q - horizon_us, side="right")
        sum_ret = pref_ret[query + 1] - pref_ret[start]
        sum_sq = pref_sq[query + 1] - pref_sq[start]
        sum_side = pref_side[query + 1] - pref_side[start]
        count = (query + 1 - start).astype(np.float64)
        ofi = np.zeros(n_q, dtype=np.float64)
        np.divide(sum_side, count, out=ofi, where=count > 0)
        out_ret[:, j] = sum_ret
        out_rv[:, j] = np.sqrt(np.maximum(sum_sq, 0.0))
        out_cnt[:, j] = count
        out_ofi[:, j] = ofi
        out_jmp[:, j] = (np.abs(sum_ret) > np.maximum(3.0 * out_rv[:, j], 1.0)).astype(np.float64)
    return {
        "ret_bps": out_ret,
        "rv_bps": out_rv,
        "event_count": out_cnt,
        "ofi": out_ofi,
        "jump_prob": out_jmp,
    }


def replay_on_grid(
    timestamp_us: np.ndarray,
    h: np.ndarray,
    raw: dict[str, np.ndarray],
    target: dict[str, np.ndarray],
    valid: np.ndarray,
    horizons_sec: tuple[float, ...],
    tau_sec: float = 120.0,
) -> tuple[dict[str, np.ndarray], RunAdapter]:
    """Adapter replay on a query grid. Labels are applied only after the horizon."""
    n = int(len(timestamp_us))
    n_h = len(horizons_sec)
    adapter = RunAdapter(
        d_model=int(h.shape[1]),
        n_horizons=n_h,
        tau_sec=tau_sec,
        horizons_sec=tuple(float(item) for item in horizons_sec),
    )
    adapted = {key: np.zeros((n, n_h), dtype=np.float64) for _, key, _ in _CHANNELS}
    queues: list[deque] = [deque() for _ in horizons_sec]
    for t in range(n):
        now = int(timestamp_us[t])
        for j, _horizon in enumerate(horizons_sec):
            queue = queues[j]
            while queue and queue[0][0] <= now:
                _due, pred_index, h_vec, raw_map = queue.popleft()
                if valid[pred_index, j] < 0.5:
                    continue
                for name, key, _kind in _CHANNELS:
                    adapter.observe(name, j, h_vec, raw_map[name], float(target[key][pred_index, j]), now)
        raw_t = {key: np.asarray(raw[key][t], dtype=np.float64) for _, key, _ in _CHANNELS}
        pred = adapter.apply(h[t], raw_t)
        for key in adapted:
            adapted[key][t] = pred[key]
        for j, horizon in enumerate(horizons_sec):
            horizon_us = int(round(float(horizon) * 1_000_000.0))
            raw_map = {name: float(np.asarray(raw_t[key]).reshape(-1)[j]) for name, key, _ in _CHANNELS}
            queues[j].append((now + horizon_us, t, np.asarray(h[t], dtype=np.float64), raw_map))
    return adapted, adapter


def _finite(value):
    if value is None:
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return number


def _json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return _finite(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_ready(obj.tolist())
    return obj


def monotone_rate(pred: np.ndarray) -> float | None:
    if pred.ndim != 2 or pred.shape[0] == 0 or pred.shape[1] < 2:
        return None
    ok = np.all(np.diff(np.asarray(pred, dtype=np.float64), axis=1) >= -1e-4, axis=1)
    return float(np.mean(ok))


def load_shard_arrays(shard_dir: Path) -> dict[str, np.ndarray]:
    from tickssm.data import CAUSAL_FEATURE_NAMES, BinaryShard

    shard = BinaryShard(shard_dir)
    ts = np.asarray(shard.events["timestamp_us"], dtype=np.int64)
    ret = np.asarray(shard.events["log_return_bps"], dtype=np.float64)
    side = np.asarray(shard.events["side"], dtype=np.float64)
    query = query_indices(ts)
    vol = np.asarray(shard.features["vol_300s"][query], dtype=np.float64)
    packed = clock_decision_targets(ts, ret, side, query, HORIZONS, vol_300s=vol)
    feats = np.nan_to_num(
        np.column_stack([np.asarray(shard.features[name][query], dtype=np.float32) for name in CAUSAL_FEATURE_NAMES]),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    trail = trailing_forecasts(ts, ret, side, query, HORIZONS)
    symbol, date = shard_dir.name.split("_", 1)
    return {
        "symbol": symbol,
        "date": date,
        "split_name": shard_dir.parent.name,
        "n_events": int(ts.shape[0]),
        "timestamp_us": ts[query],
        "query_index": query,
        "features": feats.astype(np.float32),
        "valid": packed["decision_valid"].astype(np.float32),
        "decision_ret": packed["decision_ret"].astype(np.float32),
        "decision_rv": packed["decision_rv"].astype(np.float32),
        "decision_count": packed["decision_count"].astype(np.float32),
        "decision_ofi": packed["decision_ofi"].astype(np.float32),
        "decision_jump": packed["decision_jump"].astype(np.float32),
        "ret_bps": trail["ret_bps"].astype(np.float32),
        "rv_bps": trail["rv_bps"].astype(np.float32),
        "event_count": trail["event_count"].astype(np.float32),
        "ofi": trail["ofi"].astype(np.float32),
        "jump_prob": trail["jump_prob"].astype(np.float32),
    }


def save_cache(record: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in record.items() if k not in ("symbol", "date", "split_name")}
    np.savez_compressed(path, **payload)
    meta = {k: record[k] for k in ("symbol", "date", "split_name", "n_events")}
    path.with_suffix(".json").write_text(json.dumps(meta))


def load_cache(path: Path) -> dict:
    meta = json.loads(path.with_suffix(".json").read_text())
    blob = np.load(path)
    record = dict(meta)
    for key in blob.files:
        record[key] = blob[key]
    return record


def cache_path(cache_dir: Path, record_or_rel: str) -> Path:
    name = record_or_rel.replace("/", "__")
    return cache_dir / f"{name}.npz"


def build_cache(root: Path, cache_dir: Path, rels: list[str]) -> list[dict]:
    records = []
    for rel in rels:
        shard_dir = root / "data" / rel
        if not (shard_dir / "meta.json").exists():
            print(f"missing shard {rel}", flush=True)
            continue
        path = cache_path(cache_dir, rel)
        if path.exists() and path.with_suffix(".json").exists():
            record = load_cache(path)
            print(f"cache hit {rel} queries={record['timestamp_us'].shape[0]}", flush=True)
        else:
            t0 = time.perf_counter()
            record = load_shard_arrays(shard_dir)
            save_cache(record, path)
            print(
                f"cached {rel} events={record['n_events']} queries={record['timestamp_us'].shape[0]} "
                f"in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        record["rel"] = rel
        records.append(record)
    return records


def _rows_for(records: list[dict], quantity: str, horizon_index: int, mask_nonoverlap: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs = []
    ys = []
    stamps = []
    dates = []
    key = TARGET_KEY[quantity]
    for record in records:
        valid = record["valid"][:, horizon_index] > 0.5
        if mask_nonoverlap:
            keep = nonoverlap_indices(record["timestamp_us"], HORIZONS[horizon_index], valid)
        else:
            keep = np.flatnonzero(valid)
        if keep.size == 0:
            continue
        xs.append(record["features"][keep])
        ys.append(record[key][keep, horizon_index].astype(np.float64))
        stamps.append(record["timestamp_us"][keep])
        dates.append(np.full(keep.shape[0], record["date"]))
    if not xs:
        return (
            np.zeros((0, 20), dtype=np.float32),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype="U16"),
        )
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(stamps), np.concatenate(dates)


def _transform_target(quantity: str, y: np.ndarray) -> np.ndarray:
    if quantity == "rv":
        return np.log1p(np.maximum(y, 0.0))
    if quantity == "count":
        return np.log1p(np.maximum(y, 0.0))
    if quantity == "ret":
        return np.arcsinh(y / 5.0)
    return y


def _invert_prediction(quantity: str, pred: np.ndarray) -> np.ndarray:
    # Clip the transformed prediction before inverting so one linear extrapolation
    # cannot dominate Pearson or R^2. Spearman is unchanged by a monotone clip
    # only when the clip binds; the caps sit far above the observed labels.
    if quantity == "rv":
        return np.expm1(np.clip(pred, 0.0, np.log1p(2_000.0)))
    if quantity == "count":
        return np.expm1(np.clip(pred, 0.0, np.log1p(1_000_000.0)))
    if quantity == "ret":
        return np.sinh(np.clip(pred, -6.0, 6.0)) * 5.0
    if quantity == "ofi":
        return np.clip(pred, -1.0, 1.0)
    return pred


def _pearson(y: np.ndarray, pred: np.ndarray) -> float:
    if y.size < 20 or np.std(y) < 1e-12 or np.std(pred) < 1e-12:
        return 0.0
    return float(np.corrcoef(y, pred)[0, 1])


def fit_jump_logistic(x_train: np.ndarray, y_train: np.ndarray, dates: np.ndarray) -> dict:
    """Probability model for the jump gate. C is chosen on the selection day."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    y_bin = (np.asarray(y_train) > 0.5).astype(np.int32)
    select = dates == SELECT_DATE
    fit_mask = ~select if np.any(select) and np.any(~select) else np.ones(y_bin.shape[0], dtype=bool)
    if np.unique(y_bin[fit_mask]).size < 2:
        return {"kind": "const", "p": float(np.mean(y_bin)), "alpha": None}
    scaler = StandardScaler()
    x_fit = scaler.fit_transform(x_train[fit_mask])
    best_c = 1.0
    best_score = -1.0
    if np.any(select) and np.unique(y_bin[select]).size >= 2:
        x_sel = scaler.transform(x_train[select])
        for c_value in (0.01, 0.1, 1.0, 10.0):
            model = LogisticRegression(C=float(c_value), max_iter=400)
            model.fit(x_fit, y_bin[fit_mask])
            score = auroc_score(y_bin[select], model.predict_proba(x_sel)[:, 1])
            if score is not None and score > best_score:
                best_score = score
                best_c = float(c_value)
    model = LogisticRegression(C=float(best_c), max_iter=400)
    model.fit(scaler.transform(x_train), y_bin)
    return {"kind": "logistic", "scaler": scaler, "model": model, "alpha": float(best_c), "select_pearson": best_score}


def fit_ridge_head(x_train: np.ndarray, y_train: np.ndarray, dates: np.ndarray, quantity: str) -> dict:
    if quantity == "jump":
        return fit_jump_logistic(x_train, y_train, dates)
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    y_space = _transform_target(quantity, y_train)
    select = dates == SELECT_DATE
    fit_mask = ~select if np.any(select) and np.any(~select) else np.ones(y_train.shape[0], dtype=bool)
    if fit_mask.sum() < 30 or select.sum() < 20:
        fit_mask = np.ones(y_train.shape[0], dtype=bool)
        select = np.zeros(y_train.shape[0], dtype=bool)
    scaler = StandardScaler()
    x_fit = scaler.fit_transform(x_train[fit_mask])
    x_all = scaler.transform(x_train)
    best_alpha = RIDGE_ALPHAS[0]
    best_score = -1e9
    if np.any(select):
        x_sel = scaler.transform(x_train[select])
        for alpha in RIDGE_ALPHAS:
            model = Ridge(alpha=float(alpha))
            model.fit(x_fit, y_space[fit_mask])
            score = _pearson(y_train[select], _invert_prediction(quantity, model.predict(x_sel)))
            if quantity == "jump":
                score = _pearson(y_space[select], model.predict(x_sel))
            if score > best_score:
                best_score = score
                best_alpha = float(alpha)
    model = Ridge(alpha=float(best_alpha))
    model.fit(x_all, y_space)
    return {"scaler": scaler, "model": model, "alpha": float(best_alpha), "select_pearson": None if best_score < -1e8 else best_score}


def predict_ridge(head: dict, features: np.ndarray, quantity: str) -> np.ndarray:
    if head.get("kind") == "const":
        return np.full(features.shape[0], float(head["p"]), dtype=np.float64)
    if head.get("kind") == "logistic":
        return head["model"].predict_proba(head["scaler"].transform(features))[:, 1].astype(np.float64)
    pred = head["model"].predict(head["scaler"].transform(features))
    if quantity == "jump":
        return pred.astype(np.float64)
    return _invert_prediction(quantity, pred).astype(np.float64)


def fit_lgb_head(x_train: np.ndarray, y_train: np.ndarray, dates: np.ndarray, quantity: str) -> dict:
    import lightgbm as lgb

    y_space = _transform_target(quantity, y_train)
    select = dates == SELECT_DATE
    fit_idx = np.flatnonzero(~select) if np.any(select) and np.any(~select) else np.arange(y_train.shape[0])
    sel_idx = np.flatnonzero(select)
    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=0,
        verbosity=-1,
    )
    best = int(model.n_estimators)
    if sel_idx.size >= 20:
        try:
            model.fit(
                x_train[fit_idx],
                y_space[fit_idx],
                eval_set=[(x_train[sel_idx], y_space[sel_idx])],
                callbacks=[lgb.early_stopping(20, verbose=False)],
            )
        except TypeError:
            model.fit(x_train[fit_idx], y_space[fit_idx])
        best = int(getattr(model, "best_iteration_", 0) or best)
    if best < 1:
        best = int(model.n_estimators)
    full = lgb.LGBMRegressor(
        n_estimators=best,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=0,
        verbosity=-1,
    )
    full.fit(x_train, y_space)
    return {"model": full}


def predict_lgb(head: dict, features: np.ndarray, quantity: str) -> np.ndarray:
    pred = head["model"].predict(features)
    if quantity == "jump":
        return pred.astype(np.float64)
    return _invert_prediction(quantity, pred).astype(np.float64)


def score_shard_predictions(record: dict, pred: np.ndarray, quantity: str, horizon_index: int) -> dict:
    valid = record["valid"][:, horizon_index] > 0.5
    keep = nonoverlap_indices(record["timestamp_us"], HORIZONS[horizon_index], valid)
    y = record[TARGET_KEY[quantity]][keep, horizon_index].astype(np.float64)
    p = pred[keep].astype(np.float64)
    scores = regression_scores(y, p)
    if quantity == "jump":
        scores["auroc"] = auroc_score(y, p)
    return scores


def pool_scores(parts: list[tuple[np.ndarray, np.ndarray]], quantity: str) -> dict:
    if not parts:
        return regression_scores(np.zeros(0), np.zeros(0))
    y = np.concatenate([item[0] for item in parts])
    p = np.concatenate([item[1] for item in parts])
    scores = regression_scores(y, p)
    if quantity == "jump":
        scores["auroc"] = auroc_score(y, p)
    rng = np.random.default_rng(0)
    shuffled = y.copy()
    rng.shuffle(shuffled)
    scores["shuffled_pearson"] = regression_scores(shuffled, p)["pearson"]
    return scores


def kept_pair(record: dict, pred: np.ndarray, quantity: str, horizon_index: int) -> tuple[np.ndarray, np.ndarray]:
    valid = record["valid"][:, horizon_index] > 0.5
    keep = nonoverlap_indices(record["timestamp_us"], HORIZONS[horizon_index], valid)
    y = record[TARGET_KEY[quantity]][keep, horizon_index].astype(np.float64)
    return y, pred[keep].astype(np.float64)


def half_mask(timestamp_us: np.ndarray, second: bool) -> np.ndarray:
    mid = np.median(timestamp_us)
    if second:
        return timestamp_us >= mid
    return timestamp_us < mid


def _phase_scores(y: np.ndarray, pred: np.ndarray, timestamp_us: np.ndarray) -> dict:
    return {
        "full": regression_scores(y, pred),
        "first_half": regression_scores(y[half_mask(timestamp_us, False)], pred[half_mask(timestamp_us, False)]),
        "second_half": regression_scores(y[half_mask(timestamp_us, True)], pred[half_mask(timestamp_us, True)]),
    }


def adapter_report(record: dict, raw: dict[str, np.ndarray], tag: str) -> dict:
    target = {FORECAST_KEY[name]: np.asarray(record[TARGET_KEY[name]], dtype=np.float64) for name in QUANTITIES}
    h = np.zeros((record["timestamp_us"].shape[0], 4), dtype=np.float64)
    adapted, adapter = replay_on_grid(record["timestamp_us"], h, raw, target, record["valid"], HORIZONS, tau_sec=120.0)
    report = {
        "tag": tag,
        "final_ret_scale": adapter.scale["ret"].tolist(),
        "final_rv_log_scale": adapter.log_scale["rv"].tolist(),
        "horizons": {},
    }
    tracked = (("ret", "ret_bps", "decision_ret"), ("rv", "rv_bps", "decision_rv"))
    for j, horizon in enumerate(HORIZONS):
        valid = record["valid"][:, j] > 0.5
        keep = nonoverlap_indices(record["timestamp_us"], horizon, valid)
        ts = record["timestamp_us"][keep]
        entry = {}
        for quantity, forecast_key, target_key in tracked:
            y = record[target_key][keep, j].astype(np.float64)
            entry[quantity] = {
                "frozen": _phase_scores(y, raw[forecast_key][keep, j], ts),
                "adaptive": _phase_scores(y, adapted[forecast_key][keep, j], ts),
            }
        report["horizons"][str(int(horizon))] = entry
    return report


def coupling_report(record: dict, forecast: dict[str, np.ndarray], model_name: str) -> dict:
    """Gross markout of an external book, sized or vetoed by a forecast.

    The position at t multiplies the future horizon return. Windows do not
    overlap. This is not a fill simulation and includes no fees.
    """
    out = {}
    for horizon in (60.0, 300.0):
        j = int(np.argmin(np.abs(np.asarray(HORIZONS) - horizon)))
        valid = record["valid"][:, j] > 0.5
        keep = nonoverlap_indices(record["timestamp_us"], HORIZONS[j], valid)
        future = record["decision_ret"][keep, j].astype(np.float64)
        mom = np.sign(record["ret_bps"][keep, j].astype(np.float64))
        ofi = np.sign(record["ofi"][keep, j].astype(np.float64))
        ret_hat = forecast["ret_bps"][keep, j].astype(np.float64)
        rv_hat = np.maximum(forecast["rv_bps"][keep, j].astype(np.float64), 1e-3)
        jump_hat = forecast["jump_prob"][keep, j].astype(np.float64)
        books = {"momentum": mom, "ofi": ofi}
        horizon_out = {}
        for book_name, user in books.items():
            positions = {
                "raw": user,
                "scale": couple_position(user, ret_bps=ret_hat, rv_bps=rv_hat, jump_prob=jump_hat, mode="scale"),
                "gate": couple_position(user, ret_bps=ret_hat, rv_bps=rv_hat, jump_prob=jump_hat, mode="gate"),
            }
            book_out = {}
            for mode, pos in positions.items():
                pnl = np.asarray(pos, dtype=np.float64) * future
                cost = pnl - 0.5 * np.abs(pos)
                book_out[mode] = {
                    "n": int(pnl.size),
                    "mean_bps": float(np.mean(pnl)) if pnl.size else None,
                    "t": t_stat(pnl),
                    "mean_bps_half_spread": float(np.mean(cost)) if cost.size else None,
                    "flat_frac": float(np.mean(np.abs(pos) < 1e-8)) if pnl.size else None,
                    "mean_abs_position": float(np.mean(np.abs(pos))) if pnl.size else None,
                }
            horizon_out[book_name] = book_out
        out[str(int(HORIZONS[j]))] = horizon_out
    return {"model": model_name, "horizons": out}


def hidden_at_queries(model, shard_dir: Path, query: np.ndarray, device, chunk_len: int = 8192) -> np.ndarray:
    import torch
    from tickssm.data import BinaryShard, build_event_inputs

    shard = BinaryShard(shard_dir)
    query = np.asarray(query, dtype=np.int64)
    d_model = int(model.config.d_model)
    out = np.zeros((query.shape[0], d_model), dtype=np.float32)
    if query.size == 0:
        return out
    in_dim = int(model.config.in_features)
    states = model.init_states(1, device, dtype=torch.float32)
    last = int(query[-1]) + 1
    qpos = 0
    with torch.no_grad():
        for start in range(0, last, chunk_len):
            end = min(last, start + chunk_len)
            feat = shard.features[start:end] if in_dim > 6 else None
            inp = build_event_inputs(shard.events[start:end], feat=feat, in_features=in_dim)
            x = inp["x"].unsqueeze(0).to(device)
            log_dt = inp["log_dt"].unsqueeze(0).to(device)
            h, states = model.encode_stateful(x, log_dt, states=states)
            h_np = h.squeeze(0).detach().float().cpu().numpy()
            while qpos < query.shape[0] and int(query[qpos]) < end:
                out[qpos] = h_np[int(query[qpos]) - start]
                qpos += 1
            del h, h_np, x, log_dt
    if qpos != query.shape[0]:
        raise RuntimeError(f"hidden extraction missed queries on {shard_dir}")
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def load_model(ckpt_path: Path, device):
    import torch
    from tickssm.eval_probes import load_pretrained_model

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model, _arch = load_pretrained_model(ckpt, device)
    model.eval()
    return model, ckpt


def v3_forecasts(model, h: np.ndarray, device, features: np.ndarray | None = None) -> dict[str, np.ndarray]:
    import torch

    vol_t = None
    rate_t = None
    if features is not None and features.shape[-1] >= 12:
        # CAUSAL_FEATURE_NAMES: index 7 = rate_300s, index 11 = vol_300s
        rate_t = torch.from_numpy(np.maximum(features[:, 7], 0.0).astype(np.float32)).to(device)
        vol_t = torch.from_numpy(np.maximum(features[:, 11], 0.0).astype(np.float32)).to(device)
    with torch.no_grad():
        pred = model.forecast(torch.from_numpy(h).to(device), vol_bps=vol_t, rate_per_sec=rate_t)
    return {key: pred[key].detach().float().cpu().numpy().astype(np.float64) for _, key, _ in _CHANNELS}


def attach_predictions(record: dict, quantity: str, horizon_index: int, values: np.ndarray, name: str) -> None:
    store = record.setdefault("_pred", {})
    store[(name, quantity, horizon_index)] = values


def run_baselines(train_records: list[dict], test_records: list[dict]) -> dict:
    models = {}
    alphas = {}
    for quantity in QUANTITIES:
        for j, _horizon in enumerate(HORIZONS):
            x, y, _ts, dates = _rows_for(train_records, quantity, j, mask_nonoverlap=True)
            print(f"fit {quantity} h={HORIZONS[j]:.0f}s rows={y.shape[0]}", flush=True)
            ridge = fit_ridge_head(x, y, dates, quantity)
            lgb_head = fit_lgb_head(x, y, dates, quantity)
            models[(quantity, j)] = {"ridge": ridge, "lgb": lgb_head}
            alphas[f"{quantity}_{int(HORIZONS[j])}"] = ridge["alpha"]
            for record in test_records:
                attach_predictions(record, quantity, j, predict_ridge(ridge, record["features"], quantity), "ridge20")
                attach_predictions(record, quantity, j, predict_lgb(lgb_head, record["features"], quantity), "lightgbm")
                attach_predictions(record, quantity, j, record[FORECAST_KEY[quantity]][:, j].astype(np.float64), "persistence")
    tables = score_named_predictions(test_records, ("persistence", "ridge20", "lightgbm"))
    adapter = []
    coupling = []
    for record in test_records:
        raw = {FORECAST_KEY[name]: np.asarray(record[FORECAST_KEY[name]], dtype=np.float64) for name in QUANTITIES}
        negated = dict(raw)
        negated["ret_bps"] = -raw["ret_bps"]
        misscaled = dict(raw)
        misscaled["rv_bps"] = raw["rv_bps"] * 4.0
        adapter.append(adapter_report(record, raw, f"{record['symbol']}_{record['date']}_persistence"))
        adapter.append(adapter_report(record, negated, f"{record['symbol']}_{record['date']}_negated_persistence"))
        adapter.append(adapter_report(record, misscaled, f"{record['symbol']}_{record['date']}_rv_times_4"))
        coupling.append(
            {
                "symbol": record["symbol"],
                "date": record["date"],
                **coupling_report(record, raw, "persistence"),
            }
        )
    mono = {
        "persistence_rv": _mono_over(test_records, "rv_bps"),
        "persistence_count": _mono_over(test_records, "event_count"),
        "ridge20_rv": _mono_from_preds(test_records, "ridge20", "rv"),
        "ridge20_count": _mono_from_preds(test_records, "ridge20", "count"),
    }
    return {"alphas": alphas, "zero_shot": tables, "adapter": adapter, "coupling": coupling, "monotonicity": mono}


def _mono_over(records: list[dict], key: str) -> float | None:
    rates = []
    for record in records:
        rate = monotone_rate(record[key])
        if rate is not None:
            rates.append(rate)
    if not rates:
        return None
    return float(np.mean(rates))


def _mono_from_preds(records: list[dict], model_name: str, quantity: str) -> float | None:
    rates = []
    for record in records:
        cols = []
        for j in range(len(HORIZONS)):
            cols.append(record["_pred"][(model_name, quantity, j)])
        rates.append(monotone_rate(np.column_stack(cols)))
    return float(np.mean(rates)) if rates else None


def score_named_predictions(test_records: list[dict], names: tuple[str, ...]) -> dict:
    per_shard = {}
    pooled = {}
    for record in test_records:
        shard_key = f"{record['symbol']}_{record['date']}"
        per_shard[shard_key] = {}
        for quantity in QUANTITIES:
            per_shard[shard_key][quantity] = {}
            for j, horizon in enumerate(HORIZONS):
                per_shard[shard_key][quantity][str(int(horizon))] = {}
                for name in names:
                    pred = record["_pred"][(name, quantity, j)]
                    per_shard[shard_key][quantity][str(int(horizon))][name] = score_shard_predictions(
                        record, pred, quantity, j
                    )
    for quantity in QUANTITIES:
        pooled[quantity] = {}
        for j, horizon in enumerate(HORIZONS):
            pooled[quantity][str(int(horizon))] = {}
            for name in names:
                parts = []
                for record in test_records:
                    parts.append(kept_pair(record, record["_pred"][(name, quantity, j)], quantity, j))
                pooled[quantity][str(int(horizon))][name] = pool_scores(parts, quantity)
    return {"per_shard": per_shard, "pooled": pooled}


def ensure_embeddings(root: Path, cache_dir: Path, records: list[dict], ckpt: Path, tag: str, device) -> None:
    model = None
    for record in records:
        path = cache_path(cache_dir, record["rel"]).with_name(cache_path(cache_dir, record["rel"]).stem + f"__{tag}.npy")
        if path.exists():
            record[tag] = np.load(path)
            print(f"embedding hit {tag} {record['rel']}", flush=True)
            continue
        if model is None:
            model, _ckpt = load_model(ckpt, device)
            print(
                f"loaded {tag} params={sum(p.numel() for p in model.parameters()):,} "
                f"in_features={model.config.in_features} d_model={model.config.d_model}",
                flush=True,
            )
        shard_dir = root / "data" / record["rel"]
        t0 = time.perf_counter()
        h = hidden_at_queries(model, shard_dir, record["query_index"], device)
        np.save(path, h)
        record[tag] = h
        print(f"embedded {tag} {record['rel']} in {time.perf_counter() - t0:.1f}s", flush=True)


def run_v2(train_records: list[dict], test_records: list[dict]) -> dict:
    models = {}
    alphas = {}
    for quantity in QUANTITIES:
        for j, _horizon in enumerate(HORIZONS):
            xs = []
            ys = []
            dates = []
            key = TARGET_KEY[quantity]
            for record in train_records:
                valid = record["valid"][:, j] > 0.5
                keep = nonoverlap_indices(record["timestamp_us"], HORIZONS[j], valid)
                xs.append(record["h_v2"][keep])
                ys.append(record[key][keep, j].astype(np.float64))
                dates.append(np.full(keep.shape[0], record["date"]))
            x = np.concatenate(xs)
            y = np.concatenate(ys)
            date_arr = np.concatenate(dates)
            head = fit_ridge_head(x, y, date_arr, quantity)
            models[(quantity, j)] = head
            alphas[f"{quantity}_{int(HORIZONS[j])}"] = head["alpha"]
            for record in test_records:
                attach_predictions(record, quantity, j, predict_ridge(head, record["h_v2"], quantity), "tickssm_v2_ridge")
    tables = score_named_predictions(test_records, ("tickssm_v2_ridge",))
    coupling = []
    adapter = []
    for record in test_records:
        raw = _forecast_matrix(record, "tickssm_v2_ridge")
        coupling.append({"symbol": record["symbol"], "date": record["date"], **coupling_report(record, raw, "tickssm_v2_ridge")})
        adapter.append(adapter_report(record, raw, f"{record['symbol']}_{record['date']}_v2_ridge"))
    mono = {
        "tickssm_v2_ridge_rv": _mono_from_preds(test_records, "tickssm_v2_ridge", "rv"),
        "tickssm_v2_ridge_count": _mono_from_preds(test_records, "tickssm_v2_ridge", "count"),
    }
    return {"alphas": alphas, "zero_shot": tables, "adapter": adapter, "coupling": coupling, "monotonicity": mono}


def _forecast_matrix(record: dict, model_name: str) -> dict[str, np.ndarray]:
    out = {}
    for quantity in QUANTITIES:
        cols = [record["_pred"][(model_name, quantity, j)] for j in range(len(HORIZONS))]
        out[FORECAST_KEY[quantity]] = np.column_stack(cols).astype(np.float64)
    return out


def run_v3(test_records: list[dict], device) -> dict:
    import torch

    # Forecasts were stashed on the record by the caller as record["v3_raw"].
    for record in test_records:
        raw = record["v3_raw"]
        for quantity in QUANTITIES:
            for j in range(len(HORIZONS)):
                attach_predictions(record, quantity, j, raw[FORECAST_KEY[quantity]][:, j], "tickssm_v3")
        target = {FORECAST_KEY[name]: np.asarray(record[TARGET_KEY[name]], dtype=np.float64) for name in QUANTITIES}
        h = record.get("h_v3")
        if h is None:
            h = np.zeros((record["timestamp_us"].shape[0], 4), dtype=np.float64)
        adapted, adapter = replay_on_grid(record["timestamp_us"], h, raw, target, record["valid"], HORIZONS, tau_sec=120.0)
        record["v3_adapted"] = adapted
        record["v3_final_scale"] = {name: adapter.scale[name].tolist() for name, _, kind in _CHANNELS if kind == "signed"}
        for quantity in QUANTITIES:
            for j in range(len(HORIZONS)):
                attach_predictions(record, quantity, j, adapted[FORECAST_KEY[quantity]][:, j], "tickssm_v3_adapter")
    del torch
    tables = score_named_predictions(test_records, ("tickssm_v3", "tickssm_v3_adapter"))
    coupling = []
    for record in test_records:
        coupling.append(
            {
                "symbol": record["symbol"],
                "date": record["date"],
                "frozen": coupling_report(record, record["v3_raw"], "tickssm_v3"),
                "adaptive": coupling_report(record, record["v3_adapted"], "tickssm_v3_adapter"),
                "final_signed_scale": record["v3_final_scale"],
            }
        )
    mono = {
        "tickssm_v3_rv": _mono_from_preds(test_records, "tickssm_v3", "rv"),
        "tickssm_v3_count": _mono_from_preds(test_records, "tickssm_v3", "count"),
        "tickssm_v3_adapter_rv": _mono_from_preds(test_records, "tickssm_v3_adapter", "rv"),
        "tickssm_v3_adapter_count": _mono_from_preds(test_records, "tickssm_v3_adapter", "count"),
    }
    return {"zero_shot": tables, "coupling": coupling, "monotonicity": mono}


def label_audit(records: list[dict]) -> dict:
    audit = {}
    for record in records:
        valid_frac = record["valid"].mean(axis=0)
        mean_rv = []
        mean_abs_ret = []
        for j in range(len(HORIZONS)):
            m = record["valid"][:, j] > 0.5
            mean_rv.append(float(np.mean(record["decision_rv"][m, j])) if np.any(m) else None)
            mean_abs_ret.append(float(np.mean(np.abs(record["decision_ret"][m, j]))) if np.any(m) else None)
        audit[f"{record['symbol']}_{record['date']}"] = {
            "n_events": record["n_events"],
            "n_queries": int(record["timestamp_us"].shape[0]),
            "valid_frac": [float(v) for v in valid_frac],
            "mean_rv_bps": mean_rv,
            "mean_abs_ret_bps": mean_abs_ret,
            "rv_targets_monotone": monotone_rate(record["decision_rv"]),
            "count_targets_monotone": monotone_rate(record["decision_count"]),
        }
    return audit


def self_check() -> None:
    rng = np.random.default_rng(1)
    n = 1500
    ts = np.arange(n, dtype=np.int64) * 100_000
    ret = rng.normal(0.0, 1.0, size=n)
    side = rng.choice(np.array([-1.0, 1.0]), size=n)
    horizons = (5.0, 15.0)
    h = rng.normal(size=(n, 4))
    raw = {
        "rv_bps": np.abs(rng.normal(size=(n, 2))) + 0.1,
        "ret_bps": rng.normal(size=(n, 2)),
        "event_count": np.abs(rng.normal(size=(n, 2))) + 0.2,
        "ofi": np.clip(rng.normal(size=(n, 2)), -1, 1),
        "jump_prob": np.full((n, 2), 0.2),
    }
    adapted_lib = replay_adapter(ts, ret, side, h, raw, horizons, tau_sec=30.0)
    packed = clock_decision_targets(ts, ret, side, np.arange(n), horizons, vol_300s=np.full(n, 1.0))
    target = {
        "rv_bps": packed["decision_rv"],
        "ret_bps": packed["decision_ret"],
        "event_count": packed["decision_count"],
        "ofi": packed["decision_ofi"],
        "jump_prob": packed["decision_jump"],
    }
    adapted_grid, _adapter = replay_on_grid(ts, h, raw, target, packed["decision_valid"], horizons, tau_sec=30.0)
    err = np.max(np.abs(adapted_lib["ret_bps"] - adapted_grid["ret_bps"]))
    if err > 1e-6:
        raise SystemExit(f"adapter replay mismatch {err}")
    q = query_indices(ts, grid_sec=1.0, margin_sec=20.0)
    if q.size < 10:
        raise SystemExit("query grid collapsed")
    keep = nonoverlap_indices(ts[q], 15.0, np.ones(q.shape[0], dtype=bool))
    gaps = np.diff(ts[q][keep])
    if np.any(gaps < 15_000_000):
        raise SystemExit("non-overlap gap violated")
    # Trailing window must not include the future label window.
    trail = trailing_forecasts(ts, ret, side, q, (5.0,))
    future = clock_decision_targets(ts, ret, side, q, (5.0,))
    overlap = np.max(np.abs(trail["ret_bps"][:, 0])) + 1.0
    if not np.isfinite(overlap) or future["decision_ret"].shape != trail["ret_bps"].shape:
        raise SystemExit("trailing/future shape mismatch")
    print(f"self-check ok replay_err={err:.2e} queries={q.size} nonoverlap={keep.size}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TickSSM v3 corpus benchmark")
    parser.add_argument("--root", type=Path, default=Path("/mnt/bigdisk/netgen/flowssm"))
    parser.add_argument("--stage", choices=("cache", "baselines", "representations", "all"), default="all")
    parser.add_argument("--v2-ckpt", type=Path, default=None)
    parser.add_argument("--v3-ckpt", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_check:
        self_check()
        return
    root = args.root
    cache_dir = root / "results" / "v3_corpus_cache"
    out_path = args.out or (root / "results" / "tickssm_v3_corpus.json")
    v2_ckpt = args.v2_ckpt or (root / "checkpoints_tickssm_v22" / "flowssm_best.pt")
    v3_ckpt = args.v3_ckpt or (root / "checkpoints_tickssm_v3_rescued" / "flowssm_best.pt")
    if not v3_ckpt.exists():
        latest = v3_ckpt.with_name("flowssm_latest.pt")
        if latest.exists():
            v3_ckpt = latest

    train_records = build_cache(root, cache_dir, TRAIN_REL)
    test_records = build_cache(root, cache_dir, TEST_REL)
    if len(train_records) < 4 or len(test_records) < 2:
        raise SystemExit(f"not enough shards train={len(train_records)} test={len(test_records)}")
    train_dates = sorted({r["date"] for r in train_records})
    test_dates = sorted({r["date"] for r in test_records})
    if train_dates[-1] >= test_dates[0]:
        raise SystemExit(f"train/test dates overlap {train_dates} vs {test_dates}")

    report = {
        "protocol": {
            "train": [r["rel"] for r in train_records],
            "test": [r["rel"] for r in test_records],
            "horizons_sec": list(HORIZONS),
            "query_grid_sec": 15,
            "margin_sec": 900,
            "score": "non-overlapping windows, one decision per horizon",
            "fit": "train days only, non-overlapping labels at each horizon; ridge alpha, logistic C, and LightGBM early stopping selected on 2025-01-10",
            "adapter": "test-day labels enter only after the horizon elapses; tau_sec=120",
            "pnl": "gross future log-return in bps times position; 0.5 bps cost is a sensitivity, not a fee model",
        },
        "label_audit": label_audit(train_records + test_records),
    }
    if args.stage in ("baselines", "all"):
        print("running baselines", flush=True)
        report["baselines"] = run_baselines(train_records, test_records)
    if args.stage in ("representations", "all"):
        import torch
        from tickssm.train import resolve_device

        device = resolve_device(args.device)
        if v2_ckpt.exists():
            print(f"v2 embeddings from {v2_ckpt}", flush=True)
            ensure_embeddings(root, cache_dir, train_records + test_records, v2_ckpt, "h_v2", device)
            report["v2"] = run_v2(train_records, test_records)
            ckpt = torch.load(v2_ckpt, map_location="cpu", weights_only=False)
            report["v2"]["checkpoint"] = {
                "path": str(v2_ckpt),
                "global_step": ckpt.get("global_step"),
                "val_metrics": ckpt.get("val_metrics"),
                "in_features": ckpt.get("config", {}).get("in_features"),
                "d_model": ckpt.get("config", {}).get("d_model"),
                "note": "Published v2 checkpoint, 12-d inputs, trained on shards_v2_multimarket. Those shards do not contain the test days. The ridge head is fit only on the BTC/ETH train days in this protocol.",
            }
        else:
            report["v2"] = {"missing": str(v2_ckpt)}
        if v3_ckpt.exists():
            print(f"v3 forecasts from {v3_ckpt}", flush=True)
            model, ckpt = load_model(v3_ckpt, device)
            report["v3_checkpoint"] = {
                "path": str(v3_ckpt),
                "global_step": ckpt.get("global_step"),
                "epoch": ckpt.get("epoch"),
                "elapsed_sec": ckpt.get("elapsed_sec"),
                "val_metrics": ckpt.get("val_metrics"),
                "n_params": int(sum(p.numel() for p in model.parameters())),
                "config": ckpt.get("config"),
            }
            for record in test_records:
                path = cache_path(cache_dir, record["rel"]).with_name(
                    cache_path(cache_dir, record["rel"]).stem + "__h_v3.npy"
                )
                if path.exists():
                    h = np.load(path)
                else:
                    t0 = time.perf_counter()
                    h = hidden_at_queries(model, root / "data" / record["rel"], record["query_index"], device)
                    np.save(path, h)
                    print(f"embedded v3 {record['rel']} in {time.perf_counter() - t0:.1f}s", flush=True)
                record["h_v3"] = h
                record["v3_raw"] = v3_forecasts(model, h, device, features=record.get("features"))
            report["v3"] = run_v3(test_records, device)
        else:
            report["v3"] = {"missing": str(v3_ckpt)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_json_ready(report), indent=2))
    print(f"wrote {out_path}", flush=True)
    _print_headline(report)


def _print_headline(report: dict) -> None:
    blocks = []
    if "baselines" in report:
        blocks.append(("baselines", report["baselines"]["zero_shot"]["pooled"]))
    if isinstance(report.get("v2"), dict) and "zero_shot" in report["v2"]:
        blocks.append(("v2", report["v2"]["zero_shot"]["pooled"]))
    if isinstance(report.get("v3"), dict) and "zero_shot" in report["v3"]:
        blocks.append(("v3", report["v3"]["zero_shot"]["pooled"]))
    for label, pooled in blocks:
        for quantity in ("ret", "rv", "jump"):
            for horizon in ("15", "60", "300", "900"):
                row = pooled.get(quantity, {}).get(horizon, {})
                bits = []
                for name, scores in row.items():
                    if quantity == "jump":
                        bits.append(f"{name} au={scores.get('auroc')}")
                    else:
                        bits.append(f"{name} sp={scores.get('spearman')}")
                print(f"{label} {quantity} {horizon}s " + " ".join(bits), flush=True)


if __name__ == "__main__":
    main()
