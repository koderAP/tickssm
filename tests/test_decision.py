"""TickSSM v3: nested horizons, causal run adaptation, strategy coupling."""

from __future__ import annotations

import numpy as np
import torch

from tickssm.decision import (
    DecisionHead,
    RunAdapter,
    clock_decision_targets,
    couple_position,
    replay_adapter,
)
from tickssm.model import FlowSSM, FlowSSMConfig, v3_preset
from tickssm.decision import OnlineRunSession


def test_anchored_head_starts_at_sqrt_time_rule() -> None:
    head = DecisionHead(8, (5.0, 15.0, 60.0, 300.0))
    head.anchor = True
    with torch.no_grad():
        head.proj[-1].weight.zero_()
        head.proj[-1].bias.zero_()
    vol = torch.tensor([10.0, 20.0, 5.0, 8.0])
    rate = torch.tensor([2.0, 4.0, 1.0, 3.0])
    pred = head(torch.randn(4, 8), vol_bps=vol, rate_per_sec=rate)
    loss = pred["rv_bps"].sum() + pred["event_count"].sum() + pred["jump_logit"].sum()
    loss.backward()
    assert head.proj[-1].weight.grad is not None
    head.zero_grad()
    with torch.no_grad():
        head.proj[-1].weight.zero_()
        head.proj[-1].bias.zero_()
    pred = head(torch.randn(4, 8), vol_bps=vol, rate_per_sec=rate)
    horizons = torch.tensor([5.0, 15.0, 60.0, 300.0])
    expected_rv = vol[:, None] * torch.sqrt(horizons / 300.0)
    expected_count = rate[:, None] * horizons
    assert torch.allclose(pred["rv_bps"], expected_rv, atol=1e-4)
    assert torch.allclose(pred["event_count"], expected_count, atol=1e-3)
    assert torch.all(pred["rv_bps"][:, 1:] + 1e-5 >= pred["rv_bps"][:, :-1])
    assert torch.all(pred["event_count"][:, 1:] + 1e-4 >= pred["event_count"][:, :-1])


def test_decision_head_is_nested() -> None:
    torch.manual_seed(0)
    head = DecisionHead(16, (5.0, 15.0, 30.0, 60.0, 300.0, 900.0))
    pred = head(torch.randn(3, 12, 16))
    var = pred["rv_bps"].pow(2)
    count = pred["event_count"]
    assert torch.all(var[..., 1:] + 1e-5 >= var[..., :-1])
    assert torch.all(count[..., 1:] + 1e-5 >= count[..., :-1])
    assert torch.all((pred["jump_prob"] > 0.0) & (pred["jump_prob"] < 1.0))


def test_clock_targets_hand_window() -> None:
    ts = np.array([0, 1_000_000, 2_000_000, 3_000_000, 6_000_000], dtype=np.int64)
    ret = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    side = np.array([1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float64)
    packed = clock_decision_targets(ts, ret, side, np.array([0]), (2.5,), vol_300s=np.array([1.0]))
    assert packed["decision_valid"][0, 0] == 1.0
    assert packed["decision_count"][0, 0] == 2.0
    assert abs(float(packed["decision_ret"][0, 0]) - 5.0) < 1e-5
    assert abs(float(packed["decision_rv"][0, 0]) - np.sqrt(13.0)) < 1e-5
    assert abs(float(packed["decision_ofi"][0, 0])) < 1e-5

    short = clock_decision_targets(ts, ret, side, np.array([0]), (0.5,), vol_300s=np.array([1.0]))
    assert short["decision_count"][0, 0] == 0.0
    assert short["decision_valid"][0, 0] == 1.0

    too_long = clock_decision_targets(ts, ret, side, np.array([0]), (10.0,), vol_300s=np.array([1.0]))
    assert too_long["decision_valid"][0, 0] == 0.0


def test_nested_variance_targets() -> None:
    rng = np.random.default_rng(3)
    n = 3000
    ts = (np.arange(n, dtype=np.int64) * 50_000)
    ret = rng.normal(0.0, 1.0, size=n)
    side = np.sign(ret)
    query = np.arange(0, n // 2, 15)
    horizons = (5.0, 15.0, 30.0, 60.0)
    vol = np.ones(len(query), dtype=np.float64)
    packed = clock_decision_targets(ts, ret, side, query, horizons, vol_300s=vol)
    ok = packed["decision_valid"][:, -1] > 0.5
    assert ok.sum() > 10
    rv = packed["decision_rv"][ok]
    count = packed["decision_count"][ok]
    assert np.all(rv[:, 1:] + 1e-4 >= rv[:, :-1])
    assert np.all(count[:, 1:] + 1e-4 >= count[:, :-1])


def test_adapter_flips_sign_after_regime_change() -> None:
    adapter = RunAdapter(d_model=4, n_horizons=1, tau_sec=4.0)
    h = np.zeros(4, dtype=np.float64)
    rng = np.random.default_rng(4)
    late_adapt = []
    late_frozen = []
    for t in range(50):
        raw = float(rng.choice([-1.0, 1.0]))
        target = -raw
        pred = adapter.apply(
            h,
            {
                "rv_bps": np.array([1.0]),
                "ret_bps": np.array([raw]),
                "event_count": np.array([1.0]),
                "ofi": np.array([0.0]),
                "jump_prob": np.array([0.2]),
            },
        )
        if t >= 30:
            late_adapt.append(abs(float(pred["ret_bps"][0]) - target))
            late_frozen.append(abs(raw - target))
        adapter.observe("ret", 0, h, raw, target, t * 1_000_000)
    assert float(np.mean(late_adapt)) < 0.5 * float(np.mean(late_frozen))


def test_adapter_rescales_volatility() -> None:
    adapter = RunAdapter(d_model=4, n_horizons=1, tau_sec=4.0)
    h = np.zeros(4, dtype=np.float64)
    pred = 1.0
    for t in range(45):
        out = adapter.apply(
            h,
            {
                "rv_bps": np.array([1.0]),
                "ret_bps": np.array([0.0]),
                "event_count": np.array([1.0]),
                "ofi": np.array([0.0]),
                "jump_prob": np.array([0.2]),
            },
        )
        pred = float(out["rv_bps"][0])
        adapter.observe("rv", 0, h, 1.0, 4.0, t * 1_000_000)
    assert abs(pred - 4.0) < 0.4


def test_replay_does_not_use_the_label_early() -> None:
    n = 6
    ts = (np.arange(n) * 1_000_000).astype(np.int64)
    ret = np.ones(n)
    side = np.ones(n)
    h = np.zeros((n, 2), dtype=np.float64)
    raw = {
        "rv_bps": np.ones((n, 1)),
        "ret_bps": np.zeros((n, 1)),
        "event_count": np.ones((n, 1)),
        "ofi": np.zeros((n, 1)),
        "jump_prob": np.full((n, 1), 0.1),
    }
    adapted = replay_adapter(ts, ret, side, h, raw, (2.0,), lr=0.5, tau_sec=10.0)
    # Horizon is 2s, so the first correction lands on the event at t=2s.
    assert abs(adapted["ret_bps"][0, 0]) < 1e-8
    assert abs(adapted["ret_bps"][1, 0]) < 1e-8
    assert abs(adapted["ret_bps"][2, 0]) > 0.05


def test_session_matches_replay_and_couples() -> None:
    n = 5
    ts = (np.arange(n) * 1_000_000).astype(np.int64)
    ret = np.ones(n)
    side = np.ones(n)
    h = np.zeros((n, 2), dtype=np.float32)
    raw = {
        "rv_bps": np.ones((n, 1), dtype=np.float32),
        "ret_bps": np.zeros((n, 1), dtype=np.float32),
        "event_count": np.ones((n, 1), dtype=np.float32),
        "ofi": np.zeros((n, 1), dtype=np.float32),
        "jump_prob": np.full((n, 1), 0.1, dtype=np.float32),
    }

    class _Head:
        horizons_sec = (2.0,)

    class _Mock:
        def __init__(self) -> None:
            self.i = 0
            self.decision_head = _Head()
            self.config = type("C", (), {"d_model": 2})()

        def eval(self):
            return self

        def init_states(self, batch_size, device, dtype=torch.float32):
            return []

        def step(self, x, log_dt, states):
            i = self.i
            self.i += 1
            return torch.tensor(h[i]).view(1, -1), states

        def forecast(self, hidden, x=None, vol_bps=None, rate_per_sec=None):
            i = self.i - 1
            return {k: torch.tensor(v[i]).view(1, -1) for k, v in raw.items()}

    session = OnlineRunSession(_Mock(), lr=0.5, tau_sec=10.0, device=torch.device("cpu"))
    got = []
    for t in range(n):
        out = session.step(
            torch.zeros(1, 6),
            torch.zeros(1, 1),
            timestamp_us=int(ts[t]),
            ret_bps=float(ret[t]),
            side=float(side[t]),
            user_position=1.0,
            couple_mode="scale",
            couple_horizon_sec=2.0,
        )
        got.append(float(out["ret_bps"][0]))
        assert "coupled_position" in out
    replay = replay_adapter(ts, ret, side, h.astype(np.float64), {k: v.astype(np.float64) for k, v in raw.items()}, (2.0,), lr=0.5, tau_sec=10.0)
    assert np.allclose(got, replay["ret_bps"][:, 0], atol=1e-5)


def test_couple_sizes_and_vetoes() -> None:
    sized = float(couple_position(1.0, ret_bps=1.0, rv_bps=40.0, jump_prob=0.1, mode="scale", target_vol_bps=10.0))
    assert abs(sized - 0.25) < 1e-8
    veto = float(couple_position(1.0, ret_bps=-5.0, rv_bps=10.0, jump_prob=0.1, mode="gate"))
    assert veto == 0.0
    hot = float(couple_position(-1.0, ret_bps=-2.0, rv_bps=10.0, jump_prob=0.9, mode="gate"))
    assert hot == 0.0
    kept = float(couple_position(-0.4, ret_bps=-1.0, rv_bps=5.0, jump_prob=0.0, mode="scale", target_vol_bps=10.0))
    assert kept < 0.0


def test_v3_preset_parameter_band_and_backward() -> None:
    model = v3_preset()
    net = FlowSSM(model)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert 3_000_000 <= n_params <= 4_000_000, n_params
    assert net.decision_head is not None
    assert net.decision_head.horizons_sec[-1] == 900.0

    torch.manual_seed(0)
    cfg = FlowSSMConfig(
        d_model=32,
        n_layers=1,
        d_state=4,
        dropout=0.0,
        jepa_horizons=(4,),
        decision_horizons_sec=(5.0, 15.0),
        decision_weight=1.0,
    )
    small = FlowSSM(cfg)
    b, length = 2, 12
    batch = {
        "x": torch.randn(b, length, cfg.in_features),
        "log_dt": torch.rand(b, length, 1),
        "dt_sec": torch.rand(b, length),
        "side": torch.where(torch.rand(b, length) > 0.5, 1.0, -1.0),
        "log_size": torch.rand(b, length),
        "z_log_size": torch.randn(b, length),
        "dprice_ticks": torch.randint(-2, 3, (b, length)).float(),
        "log_ret_bps": torch.randn(b, length),
        "decision_ret": torch.randn(b, length, 2),
        "decision_rv": torch.rand(b, length, 2),
        "decision_count": torch.rand(b, length, 2),
        "decision_ofi": torch.randn(b, length, 2).clamp(-1, 1),
        "decision_jump": torch.randint(0, 2, (b, length, 2)).float(),
        "decision_valid": torch.ones(b, length, 2),
    }
    loss = small.compute_pretrain_loss(batch)
    assert torch.isfinite(loss.total)
    assert loss.decision_loss is not None and float(loss.decision_loss.detach()) > 0.0
    loss.total.backward()
    assert small.decision_head.proj[-1].weight.grad is not None
    assert torch.isfinite(small.decision_head.proj[-1].weight.grad).all()


def test_v2_checkpoint_fields_still_load() -> None:
    cfg = FlowSSMConfig(d_model=16, n_layers=1, d_state=4, jepa_horizons=(4,))
    payload = cfg.to_dict()
    payload.pop("decision_horizons_sec")
    payload.pop("decision_weight")
    restored = FlowSSMConfig.from_dict(payload)
    assert restored.decision_horizons_sec == ()
    assert FlowSSM(restored).decision_head is None
