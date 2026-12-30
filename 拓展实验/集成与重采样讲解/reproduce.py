"""验证小组的集成规则，并用保存的逐窗预测复现报告第 10 页。只读，依赖 NumPy。"""
import csv
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).resolve().parents[1].parent
MEMBERS = ["V5", "Ridge", "RF", "XGB", "LSTM", "GRU", "TCN", "Transformer"]


def load_predictions():
    with (PROJECT / "本地实验" / "predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def reproduce_models(a):
    # 逐窗先平均预测价格，再计算误差。
    members = np.column_stack([a[k] for k in MEMBERS])
    ensemble = members.mean(axis=1)

    # 以原始收盘价还原各窗口，验证顺序与目标列，判断规则只使用前 14 天。
    prices = np.load(PROJECT / "train_data.npy", allow_pickle=False)
    w = a["window"].astype(int)
    np.testing.assert_array_equal(w, np.arange(400, 1984))
    np.testing.assert_array_equal(a["target_index"], w + 14)
    np.testing.assert_array_equal(a["actual"], prices[w + 14])
    np.testing.assert_array_equal(a["fold"], np.where(w < 1587, (w - 400) // 150 + 1, 9))
    x = prices[w[:, None] + np.arange(14)]
    np.testing.assert_array_equal(x[:, -1], a["LastPrice"])
    r1 = (x[:, -1] - x[:, -2]) / x[:, -2]
    r3 = x[:, -1] / x[:, -4] - 1
    jump = r1 > .09
    swing = (~jump) & (np.abs(r3) > .05)
    hybrid = np.where(jump | swing, a["V5"], a["Transformer"])
    np.testing.assert_allclose(ensemble, a["Ensemble"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(hybrid, a["Hybrid"])
    return ensemble, hybrid, jump, swing


def block_bootstrap(delta, block=20, repeats=5000, seed=42):
    """循环分块抽取配对误差差值，返回每一轮的均值及各块起点（从 0 开始）。"""
    n = len(delta)
    count = (n + block - 1) // block
    rng = np.random.RandomState(seed)
    starts = rng.randint(n, size=(repeats, count))
    index = (starts[:, :, None] + np.arange(block)) % n
    index = index.reshape(repeats, -1)[:, :n]
    return delta[index].mean(axis=1), starts


def main():
    a = load_predictions()
    ensemble, hybrid, jump, swing = reproduce_models(a)
    y, v5 = a["actual"], a["V5"]
    rolling = a["fold"] <= 8
    print("滚动段大涨、三日波动和普通窗口数", *(int(m[rolling].sum()) for m in (jump, swing, ~(jump | swing))))
    for w in [400, 401, 408, 555]:
        i = w - 400
        print(f"窗口 {w}  实际 {y[i]:.6f}  等权 {ensemble[i]:.6f}  V5 {v5[i]:.6f}  V12 {hybrid[i]:.6f}")
    d = abs(hybrid - y) - abs(v5 - y)
    print("各折 V12 减 V5 的 MAE 差和 MAPE 差（百分点）")
    fold_delta = []
    for k in range(1, 9):
        m = a["fold"] == k
        pair = [d[m].mean(), (100 * d[m] / y[m]).mean()]
        fold_delta.append(pair)
        print(k, *np.round(pair, 7))
    print("折等权平均差", np.mean(fold_delta, axis=0))
    for name, mask in [("滚动验证", rolling), ("末段回放", ~rolling)]:
        delta = d[mask]
        print(name, len(delta), "个窗口，V12 胜、负、平", *(int(g.sum()) for g in (delta < 0, delta > 0, delta == 0)))
        print(f"逐窗合并 MAE 差 {delta.mean():+.9f}")
        for block in [10, 20, 40]:
            means, _ = block_bootstrap(delta, block)
            lo, hi = np.percentile(means, [2.5, 97.5])
            print(f"块长 {block}，95% 区间 [{lo:+.6f}, {hi:+.6f}]，首次重采样均值 {means[0]:+.6f}")


if __name__ == "__main__":
    main()
