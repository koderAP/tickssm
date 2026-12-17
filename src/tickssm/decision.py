"""TickSSM v3 decision layer: nested multi-horizon forecasts and run-time adaptation.

The backbone stays frozen during a session. Each clock horizon is a partial sum of
the same bin-level factors, so a 5s quote and a 15min quote cannot contradict each
other on variance or trade count. A run adapter then applies a slow affine
calibration, using a label only after that horizon has elapsed, and at most once
per half-horizon so overlapping ticks do not each take a full step.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Right edges of nested clock windows. Bin i covers (h_{i-1}, h_i].
V3_HORIZONS_SEC: tuple[float, ...] = (5.0, 15.0, 30.0, 60.0, 300.0, 900.0)

# (name, forecast key, kind)
_CHANNELS: tuple[tuple[str, str, str], ...] = (
    ("rv", "rv_bps", "positive"),
    ("ret", "ret_bps", "signed"),
    ("count", "event_count", "positive"),
    ("ofi", "ofi", "signed"),
    ("jump", "jump_prob", "prob"),
)
_CHANNEL_INDEX = {name: i for i, (name, _, _) in enumerate(_CHANNELS)}


def v3_preset_kwargs() -> dict:
    """TickSSM v3 preset: 16-dim causal stream, no 1-tick shortcut, anchored nested head.

    Width is fixed at d_model=216, 6 layers (~3.55M trainable parameters, 192 KB
    constant streaming state), with full VICReg variance protection (1.0) and
    anchored multi-horizon DecisionHead trained end-to-end from step 0.
    """
    return {
        "in_features": 16,
        "d_model": 216,
        "n_layers": 6,
        "d_state": 16,
        "d_conv": 4,
        "expand": 2,
        "dropout": 0.05,
        "jepa_horizons": (16, 64, 192, 384),
        "jepa_weight": 1.0,
        "summary_weight": 1.0,
        "vicreg_weight": 1.0,
        "a_min": 1e-4,
        "clock_summary_weight": 2.0,
        "shock_jepa": True,
        "use_regime_skip": False,
        "decision_horizons_sec": V3_HORIZONS_SEC,
        "decision_weight": 3.0,
        "decision_anchor": True,
    }


def nano_preset_kwargs() -> dict:
    """TickSSM-Nano preset: ultra-low-latency (~145K params, 11 KB FP32 / 5.5 KB FP16 state).

    Engineered for sub-10 us CPU (Rust INT8) and sub-700 ns FPGA wire-to-wire inference
    on ultra-high-frequency feeds (e.g., NSE TBT, CME MBO, ITCH).
    """
    return {
        "in_features": 16,
        "d_model": 64,
        "n_layers": 2,
        "d_state": 8,
        "d_conv": 4,
        "expand": 2,
        "dropout": 0.0,
        "jepa_horizons": (16, 64, 192),
        "jepa_weight": 1.0,
        "summary_weight": 1.0,
        "vicreg_weight": 1.0,
        "a_min": 1e-4,
        "clock_summary_weight": 2.0,
        "shock_jepa": True,
        "use_regime_skip": False,
        "decision_horizons_sec": V3_HORIZONS_SEC,
        "decision_weight": 3.0,
        "decision_anchor": True,
    }


def _as_horizon_scale(scale: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Broadcast a per-example positive scale onto (..., n_bins)."""
    out = scale.to(dtype=like.dtype)
    while out.ndim < like.ndim:
        out = out.unsqueeze(-1)
    return out.clamp_min(1e-3)


class DecisionHead(nn.Module):
    """Map h_t to nested clock forecasts.

    Incremental variance and event counts are positive and summed, so realized
    variance and trade count are monotone in the horizon by construction.
    Incremental returns sum to the horizon return. Order-flow imbalance is the
    count-weighted average of per-bin imbalance. Jump probability is a separate
    Bernoulli at each horizon because a short-window jump can revert.
    """

    def __init__(self, d_model: int, horizons_sec: tuple[float, ...]) -> None:
        super().__init__()
        if len(horizons_sec) == 0:
            raise ValueError("DecisionHead requires at least one horizon")
        self.horizons_sec = tuple(float(h) for h in horizons_sec)
        self.n_bins = len(self.horizons_sec)
        self.anchor = False
        edges = [0.0, *self.horizons_sec]
        widths = [edges[i + 1] - edges[i] for i in range(self.n_bins)]
        # Not part of the checkpoint: old v3 weights load without this tensor.
        self.register_buffer("bin_widths", torch.tensor(widths, dtype=torch.float32), persistent=False)
        hidden = d_model
        self.proj = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.n_bins * 5),
        )
        nn.init.normal_(self.proj[-1].weight, std=1e-3)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(
        self,
        h: torch.Tensor,
        vol_bps: torch.Tensor | None = None,
        rate_per_sec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        raw = self.proj(h).reshape(*h.shape[:-1], self.n_bins, 5)
        ret = torch.cumsum(raw[..., 1], dim=-1)
        jump_logit = raw[..., 4]
        widths = self.bin_widths.to(dtype=raw.dtype)
        if self.anchor and vol_bps is not None:
            # Multipliers stay near 1 at init, so the forecast starts as
            # trailing 300s volatility scaled by sqrt(time), which is already
            # monotone. Each bin can move by at most e^1.5.
            unit = torch.exp(1.5 * torch.tanh(raw[..., 0]))
            vol = _as_horizon_scale(vol_bps, unit)
            rv = vol * torch.sqrt(torch.cumsum(unit * widths, dim=-1) / 300.0)
        else:
            var_inc = F.softplus(raw[..., 0]) + 1e-4
            rv = torch.sqrt(torch.cumsum(var_inc, dim=-1))
        if self.anchor and rate_per_sec is not None:
            unit_c = torch.exp(1.5 * torch.tanh(raw[..., 2]))
            rate = _as_horizon_scale(rate_per_sec, unit_c)
            count_inc = rate * unit_c * widths
        else:
            count_inc = F.softplus(raw[..., 2]) + 1e-4
        count = torch.cumsum(count_inc, dim=-1)
        signed = torch.cumsum(torch.tanh(raw[..., 3]) * count_inc, dim=-1)
        ofi = signed / count.clamp_min(1e-3)
        return {
            "rv_bps": rv,
            "ret_bps": ret,
            "event_count": count,
            "ofi": ofi,
            "jump_logit": jump_logit,
            "jump_prob": torch.sigmoid(jump_logit),
        }


def decision_loss(pred: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Masked multi-task loss on clock targets. Empty masks contribute nothing."""
    valid = batch["decision_valid"]
    denom = valid.sum().clamp_min(1.0)

    def _sl1(pred_q: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        err = F.smooth_l1_loss(pred_q, tgt, reduction="none")
        return (err * valid).sum() / denom

    rv_loss = _sl1(torch.log1p(pred["rv_bps"]), torch.log1p(batch["decision_rv"].clamp_min(0.0)))
    ret_loss = _sl1(torch.arcsinh(pred["ret_bps"] / 5.0), torch.arcsinh(batch["decision_ret"] / 5.0))
    cnt_loss = _sl1(torch.log1p(pred["event_count"]), torch.log1p(batch["decision_count"].clamp_min(0.0)))
    ofi_loss = _sl1(pred["ofi"], batch["decision_ofi"])
    # Logits, not probabilities: BCE-with-logits is the autocast-safe form.
    bce = F.binary_cross_entropy_with_logits(
        pred["jump_logit"],
        batch["decision_jump"].clamp(0.0, 1.0),
        reduction="none",
    )
    jump_loss = (bce * valid).sum() / denom
    return 2.0 * rv_loss + ret_loss + 2.0 * cnt_loss + ofi_loss + 1.5 * jump_loss


def clock_decision_targets(
    timestamp_us: np.ndarray,
    log_return_bps: np.ndarray,
    side: np.ndarray,
    query_index: np.ndarray,
    horizons_sec: tuple[float, ...],
    vol_300s: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Causal clock-time targets for each query index.

    The slice must start at or before the first query and extend through every
    event the caller is allowed to use as a label. A horizon is valid only when
    the last timestamp in the slice reaches the query time plus that horizon,
    so a split boundary that truncates the slice cannot leak from the next split.
    """
    ts = np.asarray(timestamp_us, dtype=np.int64)
    ret = np.asarray(log_return_bps, dtype=np.float64)
    sd = np.asarray(side, dtype=np.float64)
    query = np.asarray(query_index, dtype=np.int64)
    n_q = int(query.shape[0])
    n_h = len(horizons_sec)
    out_rv = np.zeros((n_q, n_h), dtype=np.float32)
    out_ret = np.zeros((n_q, n_h), dtype=np.float32)
    out_cnt = np.zeros((n_q, n_h), dtype=np.float32)
    out_ofi = np.zeros((n_q, n_h), dtype=np.float32)
    out_jmp = np.zeros((n_q, n_h), dtype=np.float32)
    out_ok = np.zeros((n_q, n_h), dtype=np.float32)
    if n_q == 0 or len(ts) == 0:
        return _pack(out_ret, out_rv, out_cnt, out_ofi, out_jmp, out_ok)

    pref_sq = np.zeros(len(ts) + 1, dtype=np.float64)
    pref_ret = np.zeros(len(ts) + 1, dtype=np.float64)
    pref_side = np.zeros(len(ts) + 1, dtype=np.float64)
    pref_sq[1:] = np.cumsum(ret * ret)
    pref_ret[1:] = np.cumsum(ret)
    pref_side[1:] = np.cumsum(sd)
    t_q = ts[query]
    last_ts = int(ts[-1])
    vol = None if vol_300s is None else np.asarray(vol_300s, dtype=np.float64)
    for j, hsec in enumerate(horizons_sec):
        hus = int(round(float(hsec) * 1_000_000.0))
        end = np.searchsorted(ts, t_q + hus, side="right")
        start = query + 1
        end = np.maximum(end, start)
        sum_sq = pref_sq[end] - pref_sq[start]
        sum_ret = pref_ret[end] - pref_ret[start]
        sum_side = pref_side[end] - pref_side[start]
        count = (end - start).astype(np.float64)
        ofi = np.zeros(n_q, dtype=np.float64)
        np.divide(sum_side, count, out=ofi, where=count > 0)
        out_rv[:, j] = np.sqrt(np.maximum(sum_sq, 0.0)).astype(np.float32)
        out_ret[:, j] = sum_ret.astype(np.float32)
        out_cnt[:, j] = count.astype(np.float32)
        out_ofi[:, j] = ofi.astype(np.float32)
        out_ok[:, j] = (last_ts >= t_q + hus).astype(np.float32)
        if vol is not None:
            thr = np.maximum(3.0 * vol, 1.0)
            out_jmp[:, j] = (np.abs(sum_ret) > thr).astype(np.float32)
    return _pack(out_ret, out_rv, out_cnt, out_ofi, out_jmp, out_ok)


def _pack(ret, rv, count, ofi, jump, valid) -> dict[str, np.ndarray]:
    return {
        "decision_ret": ret,
        "decision_rv": rv,
        "decision_count": count,
        "decision_ofi": ofi,
        "decision_jump": jump,
        "decision_valid": valid,
    }


def _logit(p: np.ndarray | float) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped))


class RunAdapter:
    """Session-local affine calibration of a frozen decision head.

    State is created at the start of a run and is not part of the checkpoint.
    Signed channels use `scale * raw + bias`, so a regime that flips the sign of
    a forecast can be tracked without touching the backbone. Positive channels
    use a multiplicative scale. Updates are skipped until half a horizon has
    passed since the previous update on that channel, because successive ticks
    share almost the same future window.
    """

    def __init__(
        self,
        d_model: int,
        n_horizons: int,
        *,
        lr: float = 0.05,
        tau_sec: float = 120.0,
        horizons_sec: tuple[float, ...] = (),
        min_gap_frac: float = 0.5,
        a_clip: float = 5.0,
    ) -> None:
        self.d_model = int(d_model)
        self.n_horizons = int(n_horizons)
        self.lr = float(lr)
        self.tau_sec = float(tau_sec)
        self.a_clip = float(a_clip)
        self.min_gap_frac = float(min_gap_frac)
        h = self.n_horizons
        self.scale = {name: np.ones(h, dtype=np.float64) for name, _, _ in _CHANNELS}
        self.bias = {name: np.zeros(h, dtype=np.float64) for name, _, _ in _CHANNELS}
        self.log_scale = {name: np.zeros(h, dtype=np.float64) for name, _, kind in _CHANNELS if kind == "positive"}
        self.pos_mean = {name: np.zeros(h, dtype=np.float64) for name, _, kind in _CHANNELS if kind == "positive"}
        self.pos_sq = {name: np.zeros(h, dtype=np.float64) for name, _, kind in _CHANNELS if kind == "positive"}
        self.s_rr = {name: np.zeros(h, dtype=np.float64) for name, _, kind in _CHANNELS if kind == "signed"}
        self.s_ry = {name: np.zeros(h, dtype=np.float64) for name, _, kind in _CHANNELS if kind == "signed"}
        self.s_r = {name: np.zeros(h, dtype=np.float64) for name, _, kind in _CHANNELS if kind == "signed"}
        self.s_y = {name: np.zeros(h, dtype=np.float64) for name, _, kind in _CHANNELS if kind == "signed"}
        self.s_yy = {name: np.zeros(h, dtype=np.float64) for name, _, kind in _CHANNELS if kind == "signed"}
        self.neg_streak = {name: np.zeros(h, dtype=np.int32) for name, _, kind in _CHANNELS if kind == "signed"}
        self.shrink = 0.05
        self.last_us = {name: np.full(h, -1, dtype=np.int64) for name, _, _ in _CHANNELS}
        self.gap_us = np.zeros(h, dtype=np.int64)
        for j, hsec in enumerate(tuple(horizons_sec)[:h]):
            self.gap_us[j] = int(round(float(hsec) * self.min_gap_frac * 1_000_000.0))

    def apply(self, h: np.ndarray, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Correct one hidden state. `h` is (d_model,), each raw value is (n_horizons,)."""
        h_vec = np.asarray(h, dtype=np.float64).reshape(-1)
        if h_vec.shape[0] != self.d_model:
            raise ValueError(f"expected h dim {self.d_model}, got {h_vec.shape[0]}")
        del h_vec
        out: dict[str, np.ndarray] = {}
        for name, key, kind in _CHANNELS:
            r = np.asarray(raw[key], dtype=np.float64).reshape(-1)
            if kind == "positive":
                pred = np.maximum(r, 0.0) * np.exp(self.log_scale[name])
            elif kind == "signed":
                pred = r * self.scale[name] + self.bias[name]
            else:
                pred = 1.0 / (1.0 + np.exp(-(np.asarray(_logit(r)) + self.bias[name])))
            out[key] = pred.astype(np.float64)
        return out

    def observe(
        self,
        quantity: str,
        horizon_index: int,
        h: np.ndarray,
        raw: float,
        target: float,
        timestamp_us: int,
    ) -> None:
        """One causal update for a forecast whose horizon has already elapsed."""
        del h
        name = quantity
        kind = _CHANNELS[_CHANNEL_INDEX[name]][2]
        j = int(horizon_index)
        last = int(self.last_us[name][j])
        if last >= 0 and int(timestamp_us) - last < int(self.gap_us[j]):
            return
        r = float(raw)
        y = float(target)
        if kind == "positive":
            self._update_positive(name, j, r, y, int(timestamp_us))
        elif kind == "signed":
            self._update_signed(name, j, r, y, int(timestamp_us))
        else:
            self._update_prob(name, j, r, y, int(timestamp_us))

    def _alpha(self, name: str, j: int, timestamp_us: int) -> float:
        last = int(self.last_us[name][j])
        if last < 0:
            dt = self.tau_sec
        else:
            dt = max(0.0, (timestamp_us - last) * 1e-6)
        self.last_us[name][j] = timestamp_us
        # One window must not dominate. Half-horizon gaps already thin the updates.
        return min(0.08, 1.0 - math.exp(-dt / max(self.tau_sec, 1e-6)))

    def _update_positive(self, name: str, j: int, raw: float, target: float, timestamp_us: int) -> None:
        alpha = self._alpha(name, j, timestamp_us)
        ratio = (max(target, 0.0) + 1e-3) / (max(raw, 0.0) + 1e-3)
        log_ratio = float(np.clip(math.log(ratio), -1.5, 1.5))
        mean = (1.0 - alpha) * self.pos_mean[name][j] + alpha * log_ratio
        second = (1.0 - alpha) * self.pos_sq[name][j] + alpha * log_ratio * log_ratio
        self.pos_mean[name][j] = mean
        self.pos_sq[name][j] = second
        # A stable level error is applied. A noisy ratio is shrunk toward
        # scale 1 so the correction does not thrash the rank of a good forecast.
        variance = max(second - mean * mean, 0.0)
        reliability = 1.0 / (1.0 + variance / 2.0)
        self.log_scale[name][j] = mean * reliability

    def _update_signed(self, name: str, j: int, raw: float, target: float, timestamp_us: int) -> None:
        alpha = self._alpha(name, j, timestamp_us)
        self.s_rr[name][j] = (1.0 - alpha) * self.s_rr[name][j] + alpha * raw * raw
        self.s_ry[name][j] = (1.0 - alpha) * self.s_ry[name][j] + alpha * raw * target
        self.s_yy[name][j] = (1.0 - alpha) * self.s_yy[name][j] + alpha * target * target
        self.s_r[name][j] = (1.0 - alpha) * self.s_r[name][j] + alpha * raw
        self.s_y[name][j] = (1.0 - alpha) * self.s_y[name][j] + alpha * target
        corr_den = math.sqrt(max(self.s_rr[name][j], 0.0) * max(self.s_yy[name][j], 0.0)) + 1e-8
        corr = self.s_ry[name][j] / corr_den
        if corr < -0.25 and self.s_rr[name][j] >= 0.25:
            self.neg_streak[name][j] += 1
        else:
            self.neg_streak[name][j] = 0
        # Leave a forecast alone until several successive updates agree the sign is wrong.
        # That keeps one noisy window from emitting a huge flipped prediction.
        # A near-constant forecast still gets a level correction.
        if self.s_rr[name][j] < 0.25:
            self.scale[name][j] = 1.0
            self.bias[name][j] = float(np.clip(self.s_y[name][j] - self.s_r[name][j], -50.0, 50.0))
        elif self.neg_streak[name][j] >= (8 if self.gap_us[j] >= 20_000_000 else 4):
            scale = (self.s_ry[name][j] + self.shrink) / (self.s_rr[name][j] + self.shrink)
            self.scale[name][j] = float(np.clip(scale, -1.5, 1.5))
            self.bias[name][j] = 0.0
        else:
            self.scale[name][j] = 1.0
            self.bias[name][j] = 0.0

    def _update_prob(self, name: str, j: int, raw: float, target: float, timestamp_us: int) -> None:
        alpha = self._alpha(name, j, timestamp_us)
        pred = float(1.0 / (1.0 + np.exp(-(_logit(raw) + self.bias[name][j]))))
        grad = float(np.clip(pred - target, -1.0, 1.0))
        self.bias[name][j] = float(np.clip(self.bias[name][j] - alpha * grad, -8.0, 8.0))


def couple_position(
    user_position: np.ndarray | float,
    *,
    ret_bps: np.ndarray | float,
    rv_bps: np.ndarray | float,
    jump_prob: np.ndarray | float,
    mode: str = "gate",
    target_vol_bps: float = 10.0,
    min_scale: float = 0.25,
    max_scale: float = 3.0,
    jump_threshold: float = 0.55,
    agreement_bps: float = 0.5,
    residual_weight: float = 0.25,
) -> np.ndarray:
    """Keep an external strategy's direction and let TickSSM size or veto it.

    `scale` vol-targets the user's position.
    `gate` does that, then flattens when jump risk is high or the return
    forecast disagrees with the user's sign.
    `residual` adds a bounded TickSSM tilt on top of the sized position.
    `blend` mixes the sized position with that tilt.
    """
    user = np.clip(np.asarray(user_position, dtype=np.float64), -1.0, 1.0)
    rv = np.maximum(np.asarray(rv_bps, dtype=np.float64), 1e-3)
    ret = np.asarray(ret_bps, dtype=np.float64)
    jump = np.asarray(jump_prob, dtype=np.float64)
    scale = np.clip(float(target_vol_bps) / rv, min_scale, max_scale)
    sized = np.clip(user * scale, -1.0, 1.0)
    tilt = np.tanh(ret / (rv + 1.0))
    if mode == "scale":
        out = sized
    elif mode == "gate":
        disagree = (np.sign(user) * ret < -float(agreement_bps)) & (np.abs(user) > 0.0)
        hot = jump >= float(jump_threshold)
        out = np.where(disagree | hot, 0.0, sized)
    elif mode == "residual":
        out = np.clip(sized + float(residual_weight) * tilt, -1.0, 1.0)
    elif mode == "blend":
        w = float(residual_weight)
        out = np.clip((1.0 - w) * sized + w * tilt, -1.0, 1.0)
    else:
        raise ValueError(f"unknown couple mode: {mode}")
    if np.ndim(user_position) == 0 and np.ndim(out) == 0:
        return out
    return np.asarray(out, dtype=np.float64)


class _Tape:
    def __init__(self) -> None:
        self.ts: list[int] = []
        self.pref_sq: list[float] = [0.0]
        self.pref_ret: list[float] = [0.0]
        self.pref_side: list[float] = [0.0]

    def append(self, timestamp_us: int, ret_bps: float, side: float) -> None:
        self.ts.append(int(timestamp_us))
        self.pref_sq.append(self.pref_sq[-1] + float(ret_bps) * float(ret_bps))
        self.pref_ret.append(self.pref_ret[-1] + float(ret_bps))
        self.pref_side.append(self.pref_side[-1] + float(side))


def realized_window(
    tape: _Tape,
    pred_index: int,
    horizon_us: int,
) -> dict[str, float]:
    """Stats on events strictly after `pred_index` and at or before pred time + horizon."""
    ts = tape.ts
    pred_ts = ts[pred_index]
    end = int(np.searchsorted(ts, pred_ts + horizon_us, side="right"))
    start = pred_index + 1
    if end < start:
        end = start
    sum_ret = tape.pref_ret[end] - tape.pref_ret[start]
    sum_sq = tape.pref_sq[end] - tape.pref_sq[start]
    sum_side = tape.pref_side[end] - tape.pref_side[start]
    count = float(end - start)
    tr0 = int(np.searchsorted(ts, pred_ts - 300_000_000, side="right"))
    trail = math.sqrt(max(tape.pref_sq[pred_index + 1] - tape.pref_sq[tr0], 0.0))
    thr = max(3.0 * trail, 1.0)
    return {
        "rv": math.sqrt(max(sum_sq, 0.0)),
        "ret": sum_ret,
        "count": count,
        "ofi": (sum_side / count) if count > 0.0 else 0.0,
        "jump": 1.0 if abs(sum_ret) > thr else 0.0,
    }


def replay_adapter(
    timestamp_us: np.ndarray,
    log_return_bps: np.ndarray,
    side: np.ndarray,
    h: np.ndarray,
    raw: dict[str, np.ndarray],
    horizons_sec: tuple[float, ...],
    adapter: RunAdapter | None = None,
    **adapter_kwargs,
) -> dict[str, np.ndarray]:
    """Walk a recorded run. The correction at t uses only horizons that have elapsed."""
    ts = np.asarray(timestamp_us, dtype=np.int64)
    ret = np.asarray(log_return_bps, dtype=np.float64)
    sd = np.asarray(side, dtype=np.float64)
    n = len(ts)
    n_h = len(horizons_sec)
    if adapter is None:
        kwargs = dict(adapter_kwargs)
        kwargs.setdefault("horizons_sec", tuple(float(hsec) for hsec in horizons_sec))
        adapter = RunAdapter(d_model=h.shape[1], n_horizons=n_h, **kwargs)
    adapted = {key: np.zeros((n, n_h), dtype=np.float64) for _, key, _ in _CHANNELS}
    tape = _Tape()
    queues: list[deque] = [deque() for _ in range(n_h)]
    for t in range(n):
        tape.append(int(ts[t]), float(ret[t]), float(sd[t]))
        _drain(adapter, tape, queues, horizons_sec, int(ts[t]))
        raw_t = {key: np.asarray(raw[key][t], dtype=np.float64) for _, key, _ in _CHANNELS}
        pred = adapter.apply(h[t], raw_t)
        for key in adapted:
            adapted[key][t] = pred[key]
        _enqueue(queues, horizons_sec, t, int(ts[t]), np.asarray(h[t], dtype=np.float64), raw_t)
    return adapted


def _enqueue(queues, horizons_sec, pred_index: int, pred_ts: int, h_vec: np.ndarray, raw_t: dict[str, np.ndarray]) -> None:
    for j, hsec in enumerate(horizons_sec):
        hus = int(round(float(hsec) * 1_000_000.0))
        raw_map = {name: float(np.asarray(raw_t[key]).reshape(-1)[j]) for name, key, _ in _CHANNELS}
        queues[j].append((pred_ts + hus, pred_index, h_vec, raw_map))


def _drain(adapter: RunAdapter, tape: _Tape, queues, horizons_sec, now_us: int) -> None:
    for j, hsec in enumerate(horizons_sec):
        hus = int(round(float(hsec) * 1_000_000.0))
        q = queues[j]
        while q and q[0][0] <= now_us:
            _, pred_index, h_vec, raw_map = q.popleft()
            stats = realized_window(tape, pred_index, hus)
            for name, _, _ in _CHANNELS:
                adapter.observe(name, j, h_vec, raw_map[name], stats[name], now_us)


class OnlineRunSession:
    """O(1) SSM step plus a decision forecast corrected by the run adapter.

    Pass `user_position` from an external strategy to receive `coupled_position`
    at `couple_horizon_sec`. The adapter does not see the label for the forecast
    it just emitted.
    """

    def __init__(self, model, *, lr: float = 0.05, tau_sec: float = 120.0, device: torch.device | None = None) -> None:
        head = getattr(model, "decision_head", None)
        if head is None:
            raise ValueError("OnlineRunSession requires a model with a v3 decision head")
        self.model = model
        self.model.eval()
        self.horizons_sec = tuple(float(h) for h in head.horizons_sec)
        self.device = device or next(model.parameters()).device
        self.states = model.init_states(1, self.device, dtype=torch.float32)
        self.adapter = RunAdapter(
            d_model=int(model.config.d_model),
            n_horizons=len(self.horizons_sec),
            lr=lr,
            tau_sec=tau_sec,
            horizons_sec=self.horizons_sec,
        )
        self.tape = _Tape()
        self.queues: list[deque] = [deque() for _ in self.horizons_sec]

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        log_dt_t: torch.Tensor,
        *,
        timestamp_us: int,
        ret_bps: float,
        side: float,
        user_position: float | None = None,
        couple_mode: str = "gate",
        couple_horizon_sec: float = 60.0,
    ) -> dict:
        if x_t.dim() == 1:
            x_t = x_t.unsqueeze(0)
        if log_dt_t.dim() == 0:
            log_dt_t = log_dt_t.view(1, 1)
        elif log_dt_t.dim() == 1:
            log_dt_t = log_dt_t.view(1, -1)
        x_t = x_t.to(self.device)
        log_dt_t = log_dt_t.to(self.device)

        self.tape.append(int(timestamp_us), float(ret_bps), float(side))
        _drain(self.adapter, self.tape, self.queues, self.horizons_sec, int(timestamp_us))

        h, self.states = self.model.step(x_t, log_dt_t, self.states)
        raw_t = self.model.forecast(h, x=x_t)
        h_np = h.detach().float().reshape(-1).cpu().numpy()
        raw_np = {key: raw_t[key].detach().float().reshape(-1).cpu().numpy() for _, key, _ in _CHANNELS}
        pred_index = len(self.tape.ts) - 1
        adapted = self.adapter.apply(h_np, raw_np)
        _enqueue(self.queues, self.horizons_sec, pred_index, int(timestamp_us), h_np.astype(np.float64), raw_np)
        adapted["horizons_sec"] = self.horizons_sec
        if user_position is not None:
            hi = int(np.argmin(np.abs(np.asarray(self.horizons_sec) - float(couple_horizon_sec))))
            coupled = couple_position(
                user_position,
                ret_bps=float(adapted["ret_bps"][hi]),
                rv_bps=float(adapted["rv_bps"][hi]),
                jump_prob=float(adapted["jump_prob"][hi]),
                mode=couple_mode,
            )
            adapted["coupled_position"] = float(np.asarray(coupled).reshape(-1)[0])
            adapted["couple_horizon_sec"] = float(self.horizons_sec[hi])
        return adapted
