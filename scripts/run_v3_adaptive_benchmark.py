"""Controlled study for TickSSM v3 run-time adaptation.

Synthetic tape with one latent factor. Order flow always follows the factor.
Returns follow it before the break and oppose it after, while return persistence
stays valid in both steady states. Baselines are fit only before the break.
The adapter updates only after each horizon elapses.

This is a mechanism check, not the exchange-shard leaderboard.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from tickssm.decision import clock_decision_targets, couple_position, replay_adapter
from tickssm.model import FlowSSM, FlowSSMConfig
from tickssm.train import resolve_device

HORIZONS = (5.0, 15.0, 30.0, 60.0)
CHANNELS = ("rv_bps", "ret_bps", "event_count", "ofi", "jump_prob")


def _trailing(ts: np.ndarray, pref: np.ndarray, window_us: int) -> np.ndarray:
    start = np.searchsorted(ts, ts - window_us, side="right")
    return pref[1:] - pref[start]


def simulate(n: int = 8000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    ret = np.zeros(n)
    side = np.zeros(n)
    dt = np.zeros(n)
    ts = np.zeros(n, dtype=np.int64)
    log_size = np.zeros(n)
    z_size = np.zeros(n)
    mu = 0.0
    sig = 1.1
    mean_sz = 0.0
    var_sz = 1.0
    t = 1_700_000_000_000_000
    break_i = int(n * 0.60)
    for i in range(n):
        beta = -1.0 if i >= break_i else 1.0
        sig_star = 2.4 if i >= break_i else 1.1
        dt[i] = float(rng.exponential(1.0 / 8.0))
        decay = math.exp(-dt[i] / 25.0)
        mu = decay * mu + 2.2 * math.sqrt(max(1.0 - decay * decay, 0.0)) * float(rng.normal())
        w = 1.0 - math.exp(-dt[i] / 40.0)
        sig = sig_star if i == 0 else (1.0 - w) * sig + w * sig_star
        t += int(max(dt[i], 1e-4) * 1_000_000.0)
        ts[i] = t
        ret[i] = beta * mu + sig * float(rng.normal())
        side[i] = 1.0 if rng.random() < 1.0 / (1.0 + math.exp(-0.9 * mu)) else -1.0
        log_size[i] = float(np.log1p(rng.lognormal(-0.4, 0.35)))
        z_size[i] = float(np.clip((log_size[i] - mean_sz) / math.sqrt(max(var_sz, 1e-4)), -10.0, 10.0))
        delta = log_size[i] - mean_sz
        mean_sz += 1e-3 * delta
        var_sz = (1.0 - 1e-3) * (var_sz + 1e-3 * delta * delta)

    pref_ret = np.zeros(n + 1)
    pref_sq = np.zeros(n + 1)
    pref_side = np.zeros(n + 1)
    pref_one = np.zeros(n + 1)
    pref_ret[1:] = np.cumsum(ret)
    pref_sq[1:] = np.cumsum(ret * ret)
    pref_side[1:] = np.cumsum(side)
    pref_one[1:] = np.arange(1, n + 1)
    feats: dict[str, np.ndarray] = {}
    for name, us in (("5", 5_000_000), ("15", 15_000_000), ("30", 30_000_000), ("60", 60_000_000), ("300", 300_000_000)):
        feats[f"ret_{name}"] = _trailing(ts, pref_ret, us)
        feats[f"rv_{name}"] = np.sqrt(np.maximum(_trailing(ts, pref_sq, us), 0.0))
        cnt = _trailing(ts, pref_one, us)
        feats[f"cnt_{name}"] = cnt
        side_sum = _trailing(ts, pref_side, us)
        feats[f"ofi_{name}"] = np.divide(side_sum, cnt, out=np.zeros(n), where=cnt > 0)
    x = np.stack(
        [
            np.log1p(dt / 1e-3),
            side,
            log_size,
            z_size,
            np.arcsinh(np.clip(ret, -20.0, 20.0)),
            np.arcsinh(ret),
        ],
        axis=1,
    ).astype(np.float32)
    return {
        "ts": ts,
        "ret": ret,
        "side": side,
        "dt": dt.astype(np.float32),
        "x": x,
        "log_dt": np.log1p(dt / 1e-3).astype(np.float32)[:, None],
        "log_size": log_size.astype(np.float32),
        "z_size": z_size.astype(np.float32),
        "vol_300": feats["rv_300"].astype(np.float32),
        "feats": feats,
        "break_i": break_i,
    }


def _ic(y: np.ndarray, p: np.ndarray) -> float:
    if y.size < 30 or float(np.std(y)) < 1e-8 or float(np.std(p)) < 1e-8:
        return 0.0
    return float(np.corrcoef(y, p)[0, 1])


def _fit_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, alpha: float) -> np.ndarray:
    model = Ridge(alpha=alpha)
    model.fit(x_tr, y_tr)
    return model.predict(x_te).astype(np.float64)


def train_tickssm(tape: dict, train_end: int, device: torch.device, steps: int) -> FlowSSM:
    cfg = FlowSSMConfig(
        in_features=6,
        d_model=48,
        n_layers=2,
        d_state=8,
        dropout=0.0,
        jepa_horizons=(8, 24),
        jepa_weight=0.25,
        summary_weight=0.35,
        vicreg_weight=0.1,
        a_min=1e-3,
        decision_horizons_sec=HORIZONS,
        decision_weight=2.5,
    )
    model = FlowSSM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    rng = np.random.default_rng(11)
    seq = 64
    batch = 32
    ts, ret, side = tape["ts"], tape["ret"], tape["side"]
    model.train()
    for step in range(1, steps + 1):
        cols: dict[str, list] = {k: [] for k in ("x", "log_dt", "dt", "side", "size", "z", "dpx", "ret", "dret", "drv", "dcnt", "dofi", "djmp", "dok")}
        for _ in range(batch):
            pos = int(rng.integers(0, train_end - seq - 1))
            packed = clock_decision_targets(
                ts[pos:train_end],
                ret[pos:train_end],
                side[pos:train_end],
                np.arange(seq),
                HORIZONS,
                vol_300s=tape["vol_300"][pos : pos + seq],
            )
            window = slice(pos, pos + seq)
            cols["x"].append(tape["x"][window])
            cols["log_dt"].append(tape["log_dt"][window])
            cols["dt"].append(tape["dt"][window])
            cols["side"].append(side[window].astype(np.float32))
            cols["size"].append(tape["log_size"][window])
            cols["z"].append(tape["z_size"][window])
            cols["dpx"].append(np.clip(ret[window], -10.0, 10.0).astype(np.float32))
            cols["ret"].append(ret[window].astype(np.float32))
            cols["dret"].append(packed["decision_ret"])
            cols["drv"].append(packed["decision_rv"])
            cols["dcnt"].append(packed["decision_count"])
            cols["dofi"].append(packed["decision_ofi"])
            cols["djmp"].append(packed["decision_jump"])
            cols["dok"].append(packed["decision_valid"])

        def _t(rows: list[np.ndarray]) -> torch.Tensor:
            return torch.from_numpy(np.stack(rows)).to(device)

        loss = model.compute_pretrain_loss(
            {
                "x": _t(cols["x"]),
                "log_dt": _t(cols["log_dt"]),
                "dt_sec": _t(cols["dt"]),
                "side": _t(cols["side"]),
                "log_size": _t(cols["size"]),
                "z_log_size": _t(cols["z"]),
                "dprice_ticks": _t(cols["dpx"]),
                "log_ret_bps": _t(cols["ret"]),
                "decision_ret": _t(cols["dret"]),
                "decision_rv": _t(cols["drv"]),
                "decision_count": _t(cols["dcnt"]),
                "decision_ofi": _t(cols["dofi"]),
                "decision_jump": _t(cols["djmp"]),
                "decision_valid": _t(cols["dok"]),
            }
        )
        opt.zero_grad(set_to_none=True)
        loss.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_ema()
        if step == 1 or step % 40 == 0:
            dec = 0.0 if loss.decision_loss is None else float(loss.decision_loss.detach())
            print(f"  train step {step:3d}  loss={float(loss.total.detach()):.3f}  decision={dec:.3f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def encode_forecasts(model: FlowSSM, tape: dict, device: torch.device) -> dict[str, np.ndarray]:
    n = tape["x"].shape[0]
    h = np.zeros((n, model.config.d_model), dtype=np.float32)
    states = model.init_states(1, device)
    for start in range(0, n, 256):
        end = min(n, start + 256)
        xb = torch.from_numpy(tape["x"][start:end]).unsqueeze(0).to(device)
        db = torch.from_numpy(tape["log_dt"][start:end]).unsqueeze(0).to(device)
        hb, states = model.encode_stateful(xb, db, states)
        h[start:end] = hb.squeeze(0).float().cpu().numpy()
    pred = model.forecast(torch.from_numpy(h).to(device))
    raw = {key: pred[key].float().cpu().numpy() for key in CHANNELS}
    raw["_h"] = h
    return raw


def _blank(n: int) -> dict[str, np.ndarray]:
    return {key: np.zeros((n, len(HORIZONS))) for key in CHANNELS}


def _adapt(tape: dict, raw: dict[str, np.ndarray], hidden: np.ndarray, run_start: int, tau_sec: float) -> dict[str, np.ndarray]:
    sl = slice(run_start, tape["x"].shape[0])
    adapted = replay_adapter(
        tape["ts"][sl],
        tape["ret"][sl],
        tape["side"][sl],
        hidden[sl],
        {k: raw[k][sl] for k in CHANNELS},
        HORIZONS,
        tau_sec=tau_sec,
    )
    out = {k: np.array(raw[k], copy=True) for k in CHANNELS}
    for k in CHANNELS:
        out[k][sl] = adapted[k]
    return out


def _score(name: str, pred: np.ndarray, y: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    out = {}
    for j, horizon in enumerate(HORIZONS):
        if horizon not in (15.0, 60.0):
            continue
        m = valid[:, j] > 0.5
        out[f"ret_{int(horizon)}s"] = _ic(y[m, j], pred[m, j])
    return out


def _book_stats(user: np.ndarray, ret_bps: np.ndarray, rv_bps: np.ndarray, jump: np.ndarray, y: np.ndarray, mode: str) -> dict[str, float]:
    if mode == "raw":
        pos = np.clip(user, -1.0, 1.0)
    else:
        pos = couple_position(user, ret_bps=ret_bps, rv_bps=np.maximum(rv_bps, 0.0), jump_prob=jump, mode=mode, target_vol_bps=12.0)
    pnl = np.asarray(pos, dtype=np.float64) * y
    mu = float(pnl.mean()) if pnl.size else 0.0
    sd = float(pnl.std()) if pnl.size else 0.0
    return {
        "mean_bps": mu,
        "t_stat": float(mu / (sd / np.sqrt(pnl.size))) if sd > 1e-8 and pnl.size > 2 else 0.0,
        "n": int(pnl.size),
        "flat_frac": float(np.mean(np.abs(pos) < 1e-8)) if pnl.size else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic TickSSM v3 adaptation study")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--tau-sec", type=float, default=180.0)
    args = parser.parse_args()

    device = resolve_device("auto")
    tape = simulate()
    n = tape["x"].shape[0]
    break_i = int(tape["break_i"])
    train_end = int(n * 0.42)
    run_start = int(n * 0.48)
    print(f"device={device} events={n} train_end={train_end} run_start={run_start} break={break_i}", flush=True)

    labels = clock_decision_targets(tape["ts"], tape["ret"], tape["side"], np.arange(n), HORIZONS, vol_300s=tape["vol_300"])
    tr = np.arange(300, train_end)
    tr = tr[labels["decision_valid"][tr, 1] > 0.5]
    ofi_x = np.column_stack([tape["feats"][k] for k in ("ofi_5", "ofi_15", "ofi_30")])
    flow = np.zeros((n, len(HORIZONS)))
    persist = np.zeros((n, len(HORIZONS)))
    rv_persist = np.zeros((n, len(HORIZONS)))
    ret_col = {5.0: "ret_5", 15.0: "ret_15", 30.0: "ret_30", 60.0: "ret_60"}
    rv_col = {5.0: "rv_5", 15.0: "rv_15", 30.0: "rv_30", 60.0: "rv_60"}
    for j, horizon in enumerate(HORIZONS):
        m = labels["decision_valid"][tr, j] > 0.5
        flow[:, j] = _fit_predict(ofi_x[tr][m], labels["decision_ret"][tr][m, j], ofi_x, alpha=1.0)
        x_ret = tape["feats"][ret_col[horizon]][:, None]
        x_rv = tape["feats"][rv_col[horizon]][:, None]
        persist[:, j] = _fit_predict(x_ret[tr][m], labels["decision_ret"][tr][m, j], x_ret, alpha=1.0)
        rv_persist[:, j] = np.maximum(_fit_predict(x_rv[tr][m], labels["decision_rv"][tr][m, j], x_rv, alpha=1.0), 0.0)
        print(
            f"  fit {int(horizon):>2}s  flow_train_ic={_ic(labels['decision_ret'][tr][m, j], flow[tr][m, j]):+.3f}"
            f"  persist_train_ic={_ic(labels['decision_ret'][tr][m, j], persist[tr][m, j]):+.3f}",
            flush=True,
        )

    flow_raw = _blank(n)
    flow_raw["ret_bps"] = flow
    flow_raw["rv_bps"] = np.maximum(rv_persist, 0.0)
    flow_raw["jump_prob"] = np.full((n, len(HORIZONS)), 0.05)
    persist_raw = _blank(n)
    persist_raw["ret_bps"] = persist
    persist_raw["rv_bps"] = np.maximum(rv_persist, 0.0)
    persist_raw["jump_prob"] = flow_raw["jump_prob"]

    hidden_flow = np.column_stack([ofi_x, tape["feats"]["ret_15"], tape["feats"]["rv_15"]]).astype(np.float64)
    blocks: dict[str, dict[str, np.ndarray]] = {
        "persistence": persist_raw,
        "flow": flow_raw,
        "flow_adaptive": _adapt(tape, flow_raw, hidden_flow, break_i, args.tau_sec),
        "persistence_adaptive": _adapt(tape, persist_raw, hidden_flow, break_i, args.tau_sec),
    }
    if args.steps > 0:
        print("training small TickSSM on the pre-break regime...", flush=True)
        model = train_tickssm(tape, train_end, device, steps=args.steps)
        ssm = encode_forecasts(model, tape, device)
        h = ssm.pop("_h")
        blocks["tickssm_frozen"] = {k: ssm[k] for k in CHANNELS}
        blocks["tickssm_adaptive"] = _adapt(tape, blocks["tickssm_frozen"], h.astype(np.float64), break_i, args.tau_sec)

    report: dict = {"device": str(device), "n": n, "break_i": break_i, "tau_sec": args.tau_sec, "segments": {}}
    segments = {"pre_break": np.arange(run_start, break_i), "post_break": np.arange(break_i, n)}
    for seg_name, idx in segments.items():
        print(f"\n[{seg_name}] return IC")
        print(f"{'model':<24} {'ret15':>8} {'ret60':>8}")
        rows = []
        for name, pred in blocks.items():
            scores = _score(name, pred["ret_bps"][idx], labels["decision_ret"][idx], labels["decision_valid"][idx])
            rv15 = _ic(
                labels["decision_rv"][idx][labels["decision_valid"][idx, 1] > 0.5, 1],
                pred["rv_bps"][idx][labels["decision_valid"][idx, 1] > 0.5, 1],
            )
            row = {"name": name, **scores, "rv_15s": rv15}
            rows.append(row)
            print(f"{name:<24} {scores['ret_15s']:+8.3f} {scores['ret_60s']:+8.3f}")
        report["segments"][seg_name] = rows

    hi = HORIZONS.index(15.0)
    picked = []
    next_ts = int(tape["ts"][break_i])
    for i in range(break_i, n):
        if int(tape["ts"][i]) < next_ts or labels["decision_valid"][i, hi] < 0.5:
            continue
        picked.append(i)
        next_ts = int(tape["ts"][i]) + 15_000_000
    pick = np.array(picked, dtype=np.int64)
    y = labels["decision_ret"][pick, hi]
    books = {
        "flow_follow": np.sign(tape["feats"]["ofi_15"][pick]),
        "return_persistence": np.sign(tape["feats"]["ret_15"][pick]),
    }
    coupling = {}
    print("\n[post-break 15s books] mean bps per decision")
    for book, user in books.items():
        coupling[book] = {
            "raw": _book_stats(user, y, y, np.zeros_like(y), y, "raw"),
        }
        for label, pred in (
            ("flow_gate", blocks["flow"]),
            ("flow_adaptive_gate", blocks["flow_adaptive"]),
        ):
            coupling[book][label] = _book_stats(
                user,
                pred["ret_bps"][pick, hi],
                pred["rv_bps"][pick, hi],
                pred["jump_prob"][pick, hi],
                y,
                "gate",
            )
        if "tickssm_adaptive" in blocks:
            coupling[book]["tickssm_adaptive_gate"] = _book_stats(
                user,
                blocks["tickssm_adaptive"]["ret_bps"][pick, hi],
                blocks["tickssm_adaptive"]["rv_bps"][pick, hi],
                blocks["tickssm_adaptive"]["jump_prob"][pick, hi],
                y,
                "gate",
            )
        bits = [f"{mode}={stats['mean_bps']:+.2f}/t={stats['t_stat']:+.2f}/flat={stats['flat_frac']:.2f}" for mode, stats in coupling[book].items()]
        print(f"  {book}: " + " | ".join(bits))
    report["coupling_post_break_15s"] = coupling

    out = Path("results/tickssm_v3_adaptive.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
