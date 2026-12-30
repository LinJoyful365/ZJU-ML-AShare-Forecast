"""重建两个消融版本的 Mo 推理包，并逐窗核对已有时间回测。不连接网站。"""
import csv
import importlib.util
import os
from pathlib import Path
import numpy as np

from tree import HOME, OUT, fit, forecast

ENTRY = '''"""VERSION. V5 event rules with ordinary-window corrections."""
import numpy as np


def _price(x, coefficients):
    p = x[:, -1]
    prev = x[:, -2]
    jump = (p - prev) / prev > .09
    r3 = p / x[:, -4] - 1
    swing = np.abs(r3) > .05
    flat = p == prev
    down = (np.diff(x[:, -4:], axis=1) < 0).all(axis=1)
    gain, reversal, flat_adj, down_adj = coefficients
    delta = np.select([jump, swing, flat, down],
                      [gain, np.sign(r3)*reversal, flat_adj, down_adj], default=0.)
    return (p*(1.+delta)).reshape(-1, 1)


def predict(test_x):
    x = np.asarray(test_x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 14 or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("Expected positive finite prices of shape (N, 14)")
    with np.load("results/MODELFILE", allow_pickle=False) as params:
        return _price(x, params["coefficients"])
'''


def coefficients(model, use_down):
    return np.array([model['gain'], model['reversal'], model['correction'][0],
                     model['correction'][1] if use_down else 0.])


def main():
    raw = np.load(HOME.parent.parent/'train_data.npy', allow_pickle=False)
    win = np.lib.stride_tricks.sliding_window_view(raw, 15)[:-1]
    model = fit(win[:,:14],win[:,14])
    with np.load(OUT/'v18.npz',allow_pickle=False) as saved:
        for key in model:
            np.testing.assert_array_equal(model[key],saved[key])
    with (OUT/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    for version,col,active in [('V18-A','末日平盘',(2,)),('V18-B','末日平盘+连续三跌',(2,3))]:
        use_down = 3 in active
        dest = HOME/'Mo自测'/version
        name = version.lower().replace('-','_')+'_model.npz'
        (dest/'results').mkdir(parents=True,exist_ok=True)
        code = ENTRY.replace('VERSION',version).replace('MODELFILE',name)
        (dest/'main.py').write_text(code,encoding='utf-8',newline='\n')
        weights = coefficients(model, use_down)
        np.savez(dest/'results'/name,coefficients=weights)
        spec = importlib.util.spec_from_file_location('mo_'+version,dest/'main.py')
        api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(api)
        total=0
        for fold in range(1,10):
            part = [r for r in rows if int(r['fold'])==fold]
            ids = np.array([int(r['window']) for r in part])
            i = ids[0]
            assert i==400+total
            prefix = fit(win[:i,:14],win[:i,14])
            actual = api._price(win[ids,:14],coefficients(prefix,use_down))
            np.testing.assert_array_equal(actual.ravel(),[float(r[col]) for r in part])
            total+=len(ids)
        assert total==1584
        cwd=Path.cwd()
        try:
            os.chdir(dest)
            x=np.lib.stride_tricks.sliding_window_view(raw,14)
            for ids in (np.arange(0),np.arange(1),np.arange(len(x)),np.arange(len(x))[::-1],np.arange(19999)%len(x)):
                output=api.predict(test_x=x[ids])
                assert output.shape==(len(ids),1) and np.isfinite(output).all()
                np.testing.assert_array_equal(output[:,0],forecast(x[ids],model,active))
        finally:
            os.chdir(cwd)
        print(version,'checks passed:',total,'historical windows, full fit and 19999 inputs, weights',weights)


if __name__=='__main__':
    main()
