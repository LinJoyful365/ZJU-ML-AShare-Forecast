"""全量模型接口、分支和历史评估的交叉检查。"""
import csv
import sys
import time
import numpy as np
import torch
from models import HERE, ORIGINAL, predict, states, branches, fit
from run import OUT
sys.path.insert(0, str(ORIGINAL))
import compare

torch.set_num_threads(1)
x = compare.X
j, s, _, _ = states(x)
v5 = compare.predict_v5_reference(x).reshape(-1, 1)
v12 = compare.predict_hybrid(x)
v11 = predict(x, 'V11')
v13 = predict(x)
np.testing.assert_allclose(predict(x, 'V12'), v12, atol=1e-10, rtol=0)
np.testing.assert_allclose(v11[~s], v5[~s], atol=1e-10, rtol=0)
np.testing.assert_allclose(v13, np.where(s[:, None], v11, v12), atol=1e-10, rtol=0)
np.testing.assert_allclose(v13[j], v5[j], atol=1e-10, rtol=0)
np.testing.assert_allclose(predict(x[::-1])[::-1], v13, rtol=1e-6, atol=1e-7)
np.testing.assert_allclose(predict(x[:1]), v13[:1], rtol=1e-6, atol=1e-7)
assert predict(x[:0]).shape == (0, 1)
for invalid in [np.ones((1,13)),np.ones(14),np.zeros((1,14)),np.full((1,14), np.nan)]:
    try:
        predict(invalid)
    except ValueError:
        continue
    raise AssertionError("未拦截无效输入")
flat = np.ones((2,14))
baseline, _, _, conditional, _ = branches(x, fit(flat, np.ones(2)))
np.testing.assert_array_equal(baseline, conditional)
if (HERE/'retrained'/'hybrid.npz').is_file():
    retrained = predict(x, retrained=True)
    print('Full weight prediction max difference', np.max(abs(retrained-v13)))
    np.testing.assert_allclose(retrained, v13, rtol=1e-5, atol=1e-6)
batch = np.resize(x, (19999,14))
start = time.perf_counter()
pred = predict(batch)
print('19999 windows (CPU, warm)',round(time.perf_counter()-start,4),'seconds')
assert pred.shape == (19999,1) and np.isfinite(pred).all()
np.testing.assert_allclose(pred[:len(x)], v13, rtol=1e-6, atol=1e-7)
# 独立从保存的逐窗价格重算主表，检查拼接与折均值。
with (OUT/'predictions.csv').open(encoding='utf-8-sig') as file:
    curves=list(csv.DictReader(file))
with (OUT/'summary.csv').open(encoding='utf-8-sig') as file:
    summary=list(csv.DictReader(file))
for row in summary:
    model = row['model']
    scores = np.array([compare.metrics(compare.Y[i:j],np.array([float(r[model]) for r in curves[i-400:j-400]]))
                       for i,j in compare.FOLDS])
    expected = [float(row[f'{sp}_{m}']) for sp in ('rolling','replay') for m in ('mae','mape_pct','rmse')]
    np.testing.assert_allclose(np.r_[scores[:-1].mean(axis=0), scores[-1]],expected,rtol=0,atol=1e-12)
print('Verified all branches and',len(curves),'evaluation windows')
