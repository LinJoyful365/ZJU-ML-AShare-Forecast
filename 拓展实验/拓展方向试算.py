"""第四人选题的探索性试算。仅依赖 NumPy，读取小组文件，不重训、不写入。"""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
with (ROOT / "本地实验" / "predictions.csv").open(encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))


def column(name):
    return np.array([float(row[name]) for row in rows])


v5, actual, transformer, hybrid = map(column, ["V5", "actual", "Transformer", "Hybrid"])
fold = column("fold").astype(int)
index = column("window").astype(int)
prices = np.load(ROOT / "train_data.npy", allow_pickle=False)
windows = np.lib.stride_tricks.sliding_window_view(prices, 15)[:-1]
x, y = windows[:, :-1], windows[:, -1]
p = x[:, -1]
r = np.diff(x, axis=1) / x[:, :-1]
r3 = p / x[:, -4] - 1
jump = r[:, -1] > .09
swing = (~jump) & (np.abs(r3) > .05)
ordinary = ~(jump | swing)
np.testing.assert_array_equal(index, np.arange(400, 1984))
np.testing.assert_array_equal(y[index], actual)
np.testing.assert_array_equal(np.where(ordinary[index], transformer, v5), hybrid)


def intervals(scale, rolling=True):
    # 先根据历史样本给区间，再加入当前误差。目标为 90%，校准长度为 150。
    history = []
    half = np.full(len(v5), np.nan)
    for i, (pred, obs, size) in enumerate(zip(v5, actual, scale)):
        if i >= 150:
            scores = history[-150:] if rolling else history[:150]
            half[i] = sorted(scores)[135] * size
        history.append(abs(obs / pred - 1) / size)
    return half


def show_intervals():
    constant = np.ones(len(index))
    # 探索性设定：用本窗 13 个日收益的总体标准差，截断收益至正负 10%，波动率下限 0.5%。
    sigma = np.maximum(np.std(np.clip(r[index], -.10, .10), axis=1), .005)
    models = {"固定": intervals(constant, False), "滚动": intervals(constant),
              "滚动加波动率": intervals(sigma)}
    print("校准方式 数据段 分组 覆盖数/样本数 覆盖率 平均相对全宽 平均相对区间得分（低优）")
    for method, half in models.items():
        lower, upper = v5 * (1 - half), v5 * (1 + half)
        hit = (actual >= lower) & (actual <= upper)
        miss = np.maximum(0, np.maximum(lower - actual, actual - upper))
        score = (upper - lower + 20 * miss) / v5
        for period, m in [("验证", (fold >= 2) & (fold <= 8)), ("回放", fold == 9)]:
            for group, mask in [("全体", m), ("普通", m & ordinary[index]),
                                ("三日波动", m & swing[index]), ("大涨", m & jump[index])]:
                print(method, period, group, f"{hit[mask].sum()}/{mask.sum()}",
                      f"{hit[mask].mean():.3%} {2*half[mask].mean():.3%} {score[mask].mean():.3%}")


def show_gate():
    # 单日大涨分支保持不动。三日规则由 4% 到 6% 线性过渡，5% 以下也需要算出反转分支。
    # 用各折自己的训练段重估 V5 反转系数。阈值和过渡带均未做寻优。
    soft = v5.copy()
    for k in range(1, 10):
        select = fold == k
        idx = index[select]
        train = (np.arange(len(y)) < idx[0]) & swing
        signed = (y[train] / p[train] - 1) * np.sign(r3[train])
        b = np.median(signed) * len(signed) / (len(signed) + 150)
        reversal = p[idx] * (1 + np.sign(r3[idx]) * b)
        np.testing.assert_allclose(reversal[swing[idx]], v5[select][swing[idx]], rtol=0, atol=1e-12)
        weight = np.clip((np.abs(r3[idx]) - .04) / .02, 0, 1)
        mixed = (1 - weight) * transformer[select] + weight * reversal
        soft[select] = np.where(jump[idx], v5[select], mixed)
    print("模型 八折等权 MAE 和 MAPE，末段回放 MAE 和 MAPE")
    for name, pred in [("V5", v5), ("V12", hybrid), ("三日线性过渡", soft)]:
        err = np.abs(actual - pred)
        stats = np.array([[err[fold == k].mean(), (err / actual)[fold == k].mean()]
                          for k in range(1, 10)])
        mae, mape = stats[:8].mean(axis=0)
        print(name, f"{mae:.7f} {mape:.7%} {stats[-1,0]:.7f} {stats[-1,1]:.7%}")
    print("八折中预测变化的窗口数", np.count_nonzero((fold <= 8) & (abs(soft - hybrid) > 1e-10)))


if __name__ == "__main__":
    show_intervals()
    show_gate()
