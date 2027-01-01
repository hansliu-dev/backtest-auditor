"""Strategy format adapters (audit/adapters.py + sandbox/adapter_stubs.py)."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest_leak_auditor.audit.adapters import WRAPPER_MARK, AdapterError, adapt, detect
from backtest_leak_auditor.audit.leak_tests import run_audit
from backtest_leak_auditor.sandbox import adapter_stubs as stubs
from backtest_leak_auditor.sandbox.runner import SandboxExecutor, check_policy, run_strategy

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples"


def _code(name):
    return (EX / name).read_text(encoding="utf-8")


def _by_name(rep):
    return {t.name: t for t in rep.tests}


# ------------------------------------------------------------------------------------------- detection
@pytest.mark.parametrize("code,fmt,entry", [
    ("import pandas as pd\ndef generate_signals(data):\n    return data['close'] * 0\n", "signals", "generate_signals"),
    ("def strategy(df):\n    return df.pct_change(20) > 0\n", "function", "strategy"),
    ("def signals(close):\n    return close * 0\n", "function", "signals"),
    ("def compute_weights(prices, n=20):\n    return prices * 0\n", "function", "compute_weights"),
    ("def helper(x):\n    return x\n\ndef my_rule(close, volume):\n    return helper(close) * 0\n", "function",
     "my_rule"),
    ("import vectorbt as vbt\ndef get_signals(close):\n    return close > 0, close < 0\n", "vectorbt", "get_signals"),
    ("import vectorbt as vbt\nentries = close > 1\nexits = close < 1\n"
     "pf = vbt.Portfolio.from_signals(close, entries, exits)\n", "vectorbt", "<module>"),
    ("import backtrader as bt\nclass A(bt.Strategy):\n    def next(self):\n        pass\n", "backtrader", "A"),
    ("from backtrader import Strategy\nclass B(Strategy):\n    pass\n", "backtrader", "B"),
])
def test_detect(code, fmt, entry):
    d = detect(code)
    assert (d["format"], d["entry"]) == (fmt, entry)


def test_backtrader_picks_addstrategy_class():
    code = ("import backtrader as bt\nclass A(bt.Strategy):\n    pass\nclass B(bt.Strategy):\n    pass\n"
            "cerebro = bt.Cerebro()\ncerebro.addstrategy(A)\n")
    assert detect(code)["entry"] == "A"


def test_unknown_and_forced_format_errors():
    with pytest.raises(AdapterError, match="Accepted formats"):
        adapt("x = 1\n")
    with pytest.raises(AdapterError):
        adapt(_code("vectorbt_clean.py"), "backtrader")
    assert adapt("def generate_signals(data):\n    return data['close']*0\n").format == "signals"


def test_wrapper_appended_keeps_user_lines_and_policy():
    src = _code("backtrader_clean.py")
    a = adapt(src)
    assert a.code.startswith(src.rstrip("\n")) and WRAPPER_MARK in a.code and a.line_offset == 0
    assert check_policy(a.code) == []
    assert a.strip(a.code).rstrip("\n") == src.rstrip("\n")


def test_policy_still_blocks_other_imports():
    a = adapt("import vectorbt as vbt\nimport yfinance as yf\ndef strategy(close):\n    return close*0\n")
    assert any("yfinance" in v for v in check_policy(a.code))


def test_module_wrap_without_blank_line_shifts_and_disables_localizer():
    a = adapt("import vectorbt as vbt\nentries = close > close.shift(1)\nexits = close < close.shift(1)\n")
    assert a.line_offset == 1 and not a.localizable


# ------------------------------------------------------------------------------------------- conversions
def _close(vals):
    idx = pd.bdate_range("2024-01-01", periods=len(vals))
    return pd.DataFrame(vals, index=idx, columns=[f"T{i}" for i in range(len(vals[0]))], dtype=float)


def test_signals_to_equal_weights():
    close = _close([[1, 1, 1], [1, 1, np.nan], [1, 1, 1]])
    s = pd.DataFrame([[1, -1, 1], [1, 0, 1], [0, 0, 0]], index=close.index, columns=close.columns)
    w = stubs.signals_to_weights(s, close)
    np.testing.assert_allclose(w.to_numpy(), [[1 / 3, -1 / 3, 1 / 3], [1, 0, 0], [0, 0, 0]])


def test_entries_exits_state_machine():
    close = _close([[1]] * 7)
    e = pd.DataFrame([0, 1, 1, 0, 0, 1, 1], index=close.index, columns=close.columns).astype(bool)
    x = pd.DataFrame([0, 0, 0, 1, 1, 1, 0], index=close.index, columns=close.columns).astype(bool)
    pos = stubs.positions_from_events(e, x, close)
    # entry, entry while long (no-op), exit, exit while flat (no-op), entry+exit same bar (cancel), entry
    assert pos.iloc[:, 0].tolist() == [0, 1, 1, 0, 0, 0, 1]
    both = stubs.entries_exits_to_weights(e, x, close, direction="both")
    assert both.iloc[:, 0].tolist() == [0, 1, 1, -1, -1, -1, 1]


def test_to_weights_kinds_in_sandbox(small_panel):
    close = small_panel["close"]
    cases = {
        "weights": "def compute_weights(prices):\n    return prices.notna() * 0.01\n",
        "bool": "def strategy(df):\n    return df.pct_change(20) > 0\n",
        "pm1": "import numpy as np\ndef signals(close):\n    return np.sign(close.pct_change(20)).fillna(0)\n",
        "tuple": "def get_signals(close):\n    m = close.rolling(20).mean()\n    return close > m, close < m\n",
    }
    for k, code in cases.items():
        r = run_strategy(adapt(code).code, [small_panel])
        assert r.ok, (k, r.error)
        w = r.outputs[0]
        gross = w.abs().sum(axis=1)
        if k == "weights":
            assert np.isclose(w.iloc[-1].sum(), 0.01 * close.iloc[-1].notna().sum())
        else:
            assert gross.max() <= 1 + 1e-9 and gross.iloc[-200:].gt(0.99).mean() > 0.5, k
        assert (w[close.isna()].fillna(0) == 0).all().all()


def test_vbt_stub_indicators_and_unsupported(small_panel):
    ok = ("import vectorbt as vbt\n\nclose = vbt.YFData.download('SPY').get('Close')\n"
          "fast = vbt.MA.run(close, 5)\nslow = vbt.MA.run(close, 20, ewm=True)\n"
          "entries = fast.ma_crossed_above(slow)\nexits = fast.ma_crossed_below(slow)\n"
          "pf = vbt.Portfolio.from_signals(close, entries, exits, init_cash=1000)\nprint(pf.stats())\n")
    r = run_strategy(adapt(ok).code, [small_panel])
    assert r.ok, r.error
    assert r.outputs[0].abs().sum(axis=1).max() > 0.99
    assert any("init_cash" in n for n in r.notes)
    bad = ok.replace("init_cash=1000", "sl_trail=0.05")
    r = run_strategy(adapt(bad).code, [small_panel])
    assert not r.ok and "sl_trail" in r.error and "not supported" in r.error
    sweep = ok.replace("vbt.MA.run(close, 5)", "vbt.MA.run(close, [5, 10])")
    r = run_strategy(adapt(sweep).code, [small_panel])
    assert not r.ok and "parameter sweep" in r.error


@pytest.fixture
def vbt_stub(monkeypatch):
    monkeypatch.setattr(stubs, "_register_accessor", lambda: None)
    return stubs.build_modules()["vectorbt"]


def test_vbt_stub_bbands(vbt_stub):
    close = pd.Series([10.0, 14.0, 10.0, 14.0])
    bands = vbt_stub.BBANDS.run(close, window=2, alpha=0.5)
    pd.testing.assert_series_equal(bands.middle, pd.Series([np.nan, 12.0, 12.0, 12.0]))
    pd.testing.assert_series_equal(bands.upper, pd.Series([np.nan, 13.0, 13.0, 13.0]))
    pd.testing.assert_series_equal(bands.lower, pd.Series([np.nan, 11.0, 11.0, 11.0]))
    assert bands.upper_crossed_below(close).tolist() == [False, False, False, True]
    assert bands.lower_above(close).tolist() == [False, False, True, False]
    with pytest.raises(NotImplementedError, match="parameter sweep"):
        vbt_stub.BBANDS.run(close, window=[2, 3])


def test_vbt_stub_macd(vbt_stub):
    close = pd.Series([1.0, 3.0, 9.0, 0.0])
    result = vbt_stub.MACD.run(close, fast_window=2, slow_window=3, signal_window=2)
    pd.testing.assert_series_equal(result.macd, pd.Series([np.nan, np.nan, 23 / 18, -53 / 108]))
    pd.testing.assert_series_equal(result.signal, pd.Series([np.nan, np.nan, np.nan, 8 / 81]))
    pd.testing.assert_series_equal(result.hist, pd.Series([np.nan, np.nan, np.nan, -191 / 324]))
    assert result.macd_crossed_below(0).tolist() == [False, False, False, True]
    assert result.hist_below(0).tolist() == [False, False, False, True]
    with pytest.raises(NotImplementedError, match="parameter sweep"):
        vbt_stub.MACD.run(close, signal_window=[2, 3])


# ------------------------------------------------------------------------------------------- backtrader stub
BT_HEAD = "import backtrader as bt\n\n"


def _bt_weights(body, panel):
    r = run_strategy(adapt(BT_HEAD + body).code, [panel])
    return r


def test_backtrader_line_indexing_reads_next_bar(small_panel):
    # buy when tomorrow's close is higher: the target on day t must equal sign(close[t+1] - close[t])
    body = ("class Peek(bt.Strategy):\n    def next(self):\n"
            "        if self.data.close[1] > self.data.close[0]:\n            self.order_target_size(target=1)\n"
            "        else:\n            self.order_target_size(target=0)\n")
    r = _bt_weights(body, small_panel)
    assert r.ok, r.error
    c = small_panel["close"].iloc[:, 0].dropna()
    w = r.outputs[0].iloc[:, 0].reindex(c.index)
    expect = (c.shift(-1) > c)
    assert ((w > 0) == expect).iloc[:-1].all()


def test_backtrader_sma_minperiod_and_params(small_panel):
    body = ("class S(bt.Strategy):\n    params = dict(period=15)\n    def __init__(self):\n"
            "        self.sma = bt.ind.SMA(self.data, period=self.p.period)\n        self.n = 0\n"
            "    def next(self):\n        if self.n == 0:\n            assert len(self) == self.p.period\n"
            "            assert self.sma[0] == self.sma[0]\n        self.n += 1\n"
            "        if self.data.close[0] > self.sma[0]:\n            self.buy()\n")
    r = _bt_weights(body, small_panel)
    assert r.ok, r.error


def test_backtrader_wma_hand_calculated_and_aliases(small_panel):
    vals = np.array([1.0, 2.0, 4.0, 10.0])
    for name in ("WMA", "WeightedMovingAverage", "MovingAverageWeighted"):
        ind = stubs._INDICATORS[name]
        line = ind(stubs.Line(vals, stubs._Cursor()), period=3)
        assert line.minperiod == 3
        assert np.isnan(line.vals[0]) and np.isnan(line.vals[1])
        assert np.isclose(line.vals[2], (1 * 1.0 + 2 * 2.0 + 3 * 4.0) / 6.0)
        assert np.isclose(line.vals[3], (1 * 2.0 + 2 * 4.0 + 3 * 10.0) / 6.0)

        default_line = ind(stubs.Line(np.arange(35.0), stubs._Cursor()))
        assert default_line.minperiod == 30

        single = ind(stubs.Line(vals, stubs._Cursor()), period=1)
        assert np.allclose(single.vals, vals)

        short = ind(stubs.Line(vals[:2], stubs._Cursor()), period=3)
        assert np.all(np.isnan(short.vals))

        with_nan = ind(stubs.Line(np.array([np.nan, 2.0, 4.0, 10.0, 12.0]), stubs._Cursor()), period=3)
        assert np.all(np.isnan(with_nan.vals[:3]))
        assert np.isclose(with_nan.vals[3], (1 * 2.0 + 2 * 4.0 + 3 * 10.0) / 6.0)
        assert np.isclose(with_nan.vals[4], (1 * 4.0 + 2 * 10.0 + 3 * 12.0) / 6.0)

    body = ("class S(bt.Strategy):\n    def __init__(self):\n"
            "        self.wma = bt.indicators.WMA(self.data, period=10)\n"
            "        self.wma2 = bt.ind.WeightedMovingAverage(self.data, period=10)\n"
            "        self.wma3 = bt.ind.MovingAverageWeighted(self.data, period=10)\n"
            "    def next(self):\n"
            "        if self.wma[0] == self.wma2[0] == self.wma3[0] and self.data.close[0] > self.wma[0]:\n"
            "            self.buy()\n")
    r = _bt_weights(body, small_panel)
    assert r.ok, r.error


def test_backtrader_wma_does_not_look_ahead():
    rng = np.random.default_rng(7)
    vals = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 60))
    mutated = vals.copy()
    mutated[31:] = mutated[31:] * 5.0 + 100.0
    before = stubs._INDICATORS["WMA"](stubs.Line(vals, stubs._Cursor()), period=10)
    after = stubs._INDICATORS["WMA"](stubs.Line(mutated, stubs._Cursor()), period=10)
    assert np.allclose(before.vals[:31], after.vals[:31], equal_nan=True)


def _atr_feed(high, low, close):
    return stubs.DataFeed("A", pd.date_range("2024-01-01", periods=len(close)), close,
                          high, low, close, np.ones(len(close)), stubs._Cursor())


@pytest.mark.parametrize("name", ["ATR", "AverageTrueRange"])
def test_backtrader_atr_hand_calculated_and_aliases(name):
    high = [11., 15., 9., 10., 14., 13.]
    low = [9., 13., 7., 5., 12., 11.]
    close = [10., 14., 8., 8., 13., 12.]
    ind = stubs._INDICATORS[name]

    line = ind(_atr_feed(high, low, close), period=3)
    assert line.minperiod == 4
    np.testing.assert_allclose(line.vals, [np.nan, np.nan, np.nan, 17 / 3, 52 / 9, 122 / 27])

    single = ind(_atr_feed(high, low, close), 1)
    np.testing.assert_allclose(single.vals, [np.nan, 5., 7., 5., 6., 2.])
    assert single.minperiod == 2

    short = ind(_atr_feed(high[:3], low[:3], close[:3]), period=3)
    assert np.isnan(short.vals).all()
    assert short.minperiod == 4

    default = ind(_atr_feed(high * 3, low * 3, close * 3))
    assert default.minperiod == 15
    assert np.isnan(default.vals[:14]).all()
    assert np.isfinite(default.vals[14:]).all()
    assert default.vals[14] == pytest.approx(68 / 14)

    delayed = _atr_feed(high, low, close)
    delayed.minperiod = 2
    line = ind(delayed, period=3)
    assert line.minperiod == 5
    np.testing.assert_allclose(line.vals, [np.nan, np.nan, np.nan, np.nan, 6., 14 / 3])


def test_backtrader_atr_unsupported_inputs():
    ind = stubs._INDICATORS["ATR"]
    feed = _atr_feed([11., 15.], [9., 13.], [10., 14.])
    with pytest.raises(stubs.AdapterError, match="high, low and close"):
        ind(feed.close)
    with pytest.raises(stubs.AdapterError, match="movav"):
        ind(feed, movav="SMA")
    with pytest.raises(ValueError, match="period"):
        ind(feed, period=0)


def test_backtrader_atr_does_not_look_ahead():
    rng = np.random.default_rng(7)
    close = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 60))
    high, low = close + 2.0, close - 1.0
    before = stubs._INDICATORS["ATR"](_atr_feed(high, low, close), period=10)
    high[31:] *= 5.0
    low[31:] *= 5.0
    close[31:] *= 5.0
    after = stubs._INDICATORS["ATR"](_atr_feed(high, low, close), period=10)
    np.testing.assert_allclose(before.vals[:31], after.vals[:31])


def test_backtrader_atr_clean_audit(small_panel):
    body = ("class S(bt.Strategy):\n    def __init__(self):\n"
            "        self.atr = bt.indicators.ATR(self.data, period=14)\n"
            "        self.alias = bt.ind.AverageTrueRange(self.data)\n"
            "        self.n = 0\n"
            "    def next(self):\n"
            "        if self.n == 0:\n            assert len(self) == 15\n"
            "        self.n += 1\n"
            "        assert self.atr[0] == self.alias[0]\n"
            "        if self.data.high[0] - self.data.low[0] > self.atr[0]:\n"
            "            self.order_target_size(target=1)\n"
            "        else:\n            self.order_target_size(target=0)\n")
    a = adapt(BT_HEAD + body)
    rep = run_audit(small_panel, SandboxExecutor(a.code), a.code, pbo=False)
    assert rep.clean, [x.to_dict() for x in rep.tests if x.blocking]
    assert _by_name(rep)["future_perturbation"].passed


def test_backtrader_notify_order_and_position(small_panel):
    body = ("class S(bt.Strategy):\n    def __init__(self):\n        self.order = None\n        self.fills = 0\n"
            "    def notify_order(self, order):\n        if order.status in [order.Completed]:\n"
            "            self.fills += 1\n            self.order = None\n"
            "    def next(self):\n        if self.order:\n            return\n"
            "        if not self.position:\n            self.order = self.buy()\n"
            "        elif len(self) % 10 == 0:\n            self.order = self.close()\n")
    r = _bt_weights(body, small_panel)
    assert r.ok, r.error
    w = r.outputs[0]
    assert (w > 0).any().any() and (w == 0).sum().sum() > 0      # positions open and close repeatedly


@pytest.mark.parametrize("call,msg", [
    ("self.broker.getvalue()", "broker"),
    ("bt.indicators.MACD(self.data)", "bt.indicators.MACD"),
    ("self.buy(exectype=bt.Order.Limit, price=1.0)", "exectype"),
    ("self.data.adjclose[0]", "adjclose"),
])
def test_backtrader_unsupported_fails_clearly(small_panel, call, msg):
    body = f"class S(bt.Strategy):\n    def next(self):\n        x = {call}\n"
    r = _bt_weights(body, small_panel)
    assert not r.ok and msg in r.error and "not supported" in r.error


def test_backtrader_static_rule_and_examples():
    from backtest_leak_auditor.audit.ast_scan import scan_code
    leaky = [f for f in scan_code(_code("backtrader_leaky.py")) if f.rule == "future_bar_index"]
    assert leaky and leaky[0].severity == "critical"
    assert not [f for f in scan_code(_code("backtrader_clean.py")) if f.rule == "future_bar_index"]
    # self.datas[1] is a second feed, not the future
    assert not scan_code(BT_HEAD + "class S(bt.Strategy):\n    def next(self):\n        d = self.datas[1]\n")


# ------------------------------------------------------------------------------------------- full audits
@pytest.mark.parametrize("name,leaky", [("backtrader_leaky.py", True), ("backtrader_clean.py", False),
                                        ("vectorbt_leaky.py", True), ("vectorbt_clean.py", False),
                                        ("vectorbt_stops.py", False)])
def test_examples_audit(panel, name, leaky):
    a = adapt(_code(name))
    t0 = time.time()
    rep = run_audit(panel, SandboxExecutor(a.code), a.code, pbo=False)
    by = _by_name(rep)
    assert by["future_perturbation"].passed is (not leaky)
    assert by["survivorship"].passed
    if leaky:
        lz = by["future_perturbation"].evidence["localized"]
        line = lz["entry"]["line"]
        assert lz["found"] and ("[1]" in a.code.splitlines()[line - 1] or "shift(-1)" in a.code.splitlines()[line - 1])
    else:
        assert rep.clean
    assert time.time() - t0 < 60


def test_backtrader_replay_speed_full_panel(panel):
    a = adapt(_code("backtrader_clean.py"))
    t0 = time.time()
    r = run_strategy(a.code, [panel] * 3)
    assert r.ok, r.error
    assert time.time() - t0 < 30      # ~0.3 s per 50 x 1512 dataset locally


def test_quick_fix_backtrader_leak(panel):
    from backtest_leak_auditor.audit.quickfix import quick_fix
    a = adapt(_code("backtrader_leaky.py"))
    qf = quick_fix(a.code, panel)
    assert qf["status"] == "fixed" and qf["rule"] == "future_bar_index"
    fixed = a.strip(qf["code"])
    assert WRAPPER_MARK not in fixed and "self.data.close[0]" in fixed


# ------------------------------------------------------------------------------------------- CLI
def test_cli_auto_detect_json(tmp_path, capsys):
    from backtest_leak_auditor import audit_cli
    rc = audit_cli.main([str(EX / "vectorbt_leaky.py"), str(EX / "backtrader_clean.py"), "--format", "json",
                         "--no-pbo"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1
    files = {Path(f["path"]).name: f for f in out["files"]}
    assert files["vectorbt_leaky.py"]["adapter"]["format"] == "vectorbt"
    assert not files["vectorbt_leaky.py"]["passed"] and files["backtrader_clean.py"]["passed"]
    assert files["backtrader_clean.py"]["adapter"]["format"] == "backtrader"


def test_cli_forced_wrong_format(capsys):
    from backtest_leak_auditor import audit_cli
    rc = audit_cli.main([str(EX / "vectorbt_clean.py"), "--strategy-format", "backtrader", "--no-pbo"])
    assert rc == 1 and "Could not adapt" in capsys.readouterr().out


def test_agent_loop_on_adapted_backtrader(panel):
    """The app path: pasted backtrader code -> adapter wrapper -> loop; Quick fix repairs it without an LLM."""
    from backtest_leak_auditor.agents.llm import make_llm
    from backtest_leak_auditor.agents.loop import run_audit_loop
    a = adapt(_code("backtrader_leaky.py"))
    trace = run_audit_loop("SMA trend filter", panel, make_llm(mock=True), max_iters=3, initial_code=a.code,
                           summarize=False, quick_fix=True)
    assert trace.final_status == "clean"
    assert trace.iterations[0].user_code and trace.iterations[-1].source == "quick_fix"


# ------------------------------------------------------------------------------------------- vectorbt stops (#7)
def _col(vals):
    return pd.DataFrame({"A": vals}, index=pd.date_range("2024-01-01", periods=len(vals), freq="B"))


def test_stop_loss_and_take_profit_state_machine():
    close = _col([100, 101, 94, 95, 96, 120, 100, 100])
    e = _col([1, 0, 0, 1, 0, 0, 0, 0]).astype(bool)
    x = _col([0] * 8).astype(bool)
    sl = stubs.positions_with_stops(e, x, close, sl_stop=0.05)["A"].tolist()
    assert sl == [1, 1, 0, 1, 1, 1, 1, 1]            # 94 <= 95 stops on bar 2; re-entry on the next entry signal
    tp = stubs.positions_with_stops(e, x, close, tp_stop=0.1)["A"].tolist()
    assert tp == [1, 1, 1, 1, 1, 0, 0, 0]            # 120 >= 110 takes profit on bar 5 (entry still the bar-0 close)
    both = stubs.positions_with_stops(e, x, close, sl_stop=0.05, tp_stop=0.1)["A"].tolist()
    assert both == [1, 1, 0, 1, 1, 0, 0, 0]          # second entry at 95: 120 >= 104.5 takes profit on bar 5


def test_stop_and_entry_on_same_bar_do_not_reenter_and_nan_never_triggers():
    close = _col([100, np.nan, 90, 100])
    e = _col([1, 0, 1, 0]).astype(bool)
    x = _col([0, 0, 0, 0]).astype(bool)
    assert stubs.positions_with_stops(e, x, close, sl_stop=0.05)["A"].tolist() == [1, 1, 0, 0]


def test_short_stops_mirror_long():
    close = _col([100, 99, 106, 100])
    e = _col([1, 0, 0, 0]).astype(bool)
    x = _col([0, 0, 0, 0]).astype(bool)
    assert stubs.positions_with_stops(e, x, close, sl_stop=0.05, short=True)["A"].tolist() == [-1, -1, 0, 0]
    assert stubs.positions_with_stops(e, x, close, tp_stop=0.01, short=True)["A"].tolist() == [-1, 0, 0, 0]


def test_stops_never_read_the_future():
    rng = np.random.default_rng(3)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (300, 3)), axis=0)),
                         index=pd.date_range("2024-01-01", periods=300, freq="B"), columns=list("ABC"))
    e = close > close.rolling(10).mean()
    x = close < close.rolling(30).mean()
    base = stubs.positions_with_stops(e, x, close, sl_stop=0.03, tp_stop=0.08)
    cut = 150
    scrambled = close.copy()
    scrambled.iloc[cut + 1:] = scrambled.iloc[cut + 1:].sample(frac=1, random_state=1).to_numpy()
    e2 = scrambled > scrambled.rolling(10).mean()
    x2 = scrambled < scrambled.rolling(30).mean()
    again = stubs.positions_with_stops(e2, x2, scrambled, sl_stop=0.03, tp_stop=0.08)
    pd.testing.assert_frame_equal(base.iloc[:cut + 1], again.iloc[:cut + 1])


VBT_STOPS = ("import vectorbt as vbt\n\nclose = vbt.YFData.download('SPY').get('Close')\n"
             "fast = vbt.MA.run(close, 10)\nslow = vbt.MA.run(close, 30)\n"
             "entries = fast.ma_crossed_above(slow)\nexits = fast.ma_crossed_below(slow)\n"
             "pf = vbt.Portfolio.from_signals(close, entries, exits, sl_stop=0.05, tp_stop=0.15)\n")


def test_vbt_from_signals_accepts_fixed_stops(small_panel):
    r = run_strategy(adapt(VBT_STOPS).code, [small_panel])
    assert r.ok, r.error
    assert any("sl_stop" in n for n in r.notes)
    plain = run_strategy(adapt(VBT_STOPS.replace(", sl_stop=0.05, tp_stop=0.15", "")).code, [small_panel])
    assert plain.ok and not r.outputs[0].equals(plain.outputs[0])     # the stops change the position path
    for bad, msg in [("sl_stop=-0.05", "positive"), ("sl_stop=close", "one fixed fraction")]:
        rb = run_strategy(adapt(VBT_STOPS.replace("sl_stop=0.05", bad)).code, [small_panel])
        assert not rb.ok and msg in rb.error
    both = VBT_STOPS.replace("tp_stop=0.15)", "tp_stop=0.15, direction='both')")
    rb = run_strategy(adapt(both).code, [small_panel])
    assert not rb.ok and "direction='both'" in rb.error


def test_vbt_stop_from_full_sample_volatility_is_caught(panel):
    # a stop sized from the whole sample's final return: a scramble after any cut date changes it
    leaky = VBT_STOPS.replace("pf = ", "sl = float(abs(close.iloc[-1] / close.iloc[0] - 1).mean()) / 10\npf = ")
    leaky = leaky.replace("sl_stop=0.05", "sl_stop=sl")
    for code, should_pass in [(VBT_STOPS, True), (leaky, False)]:
        a = adapt(code)
        rep = run_audit(panel, SandboxExecutor(a.code), a.code, pbo=False)
        assert _by_name(rep)["future_perturbation"].passed is should_pass
