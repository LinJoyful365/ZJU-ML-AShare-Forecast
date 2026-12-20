"""Generate publication-quality vector PDF figures for all 7 ablation axes."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
ABL = BASE / 'ablations'
FIG_DIR = ROOT / 'report_figs'
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
    'figure.dpi': 200,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.08,
})

PALETTE = {
    'navy': '#1B365D',
    'teal': '#1F7A8C',
    'coral': '#D1495B',
    'amber': '#EDAE49',
    'slate': '#5C6B73',
    'green': '#2A9D8F',
    'purple': '#6D597A',
    'light': '#CBD5E1',
}


def read_csv(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def fig01_series_and_outliers():
    prices = np.load(ROOT / 'train_data.npy')
    outliers = read_csv(ABL / 'axis0_outliers.csv')
    acf_rows = read_csv(ABL / 'axis0_acf.csv')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.3), gridspec_kw={'width_ratios': [1.35, 1.0]})

    x_idx = np.arange(len(prices))
    ax1.axvspan(0, 414, color='#E2E8F0', alpha=0.45, label='Initial fit')
    ax1.axvspan(414, 1601, color='#D8F3DC', alpha=0.35, label='Rolling val (8 folds)')
    ax1.axvspan(1601, 1998, color='#FDE2E4', alpha=0.40, label='Replay holdout')
    ax1.plot(x_idx, prices, color=PALETTE['navy'], lw=0.9)
    for o in outliers:
        idx = int(o['price_index'])
        ret = float(o['return_pct'])
        ax1.scatter([idx + 1], [prices[idx + 1]], color=PALETTE['coral'], s=28, zorder=5)
        ax1.annotate(f'idx={idx}\n({ret:+.1f}%)', xy=(idx + 1, prices[idx + 1]),
                     xytext=(idx + 90, prices[idx + 1] + (3.5 if idx != 799 else -5.5)),
                     fontsize=7.5, color=PALETTE['coral'], fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color=PALETTE['coral'], lw=0.8))
    ax1.set_title('(a) Price Series & Detected Ex-Dividend Jumps')
    ax1.set_xlabel('Observation index')
    ax1.set_ylabel('Closing price')
    ax1.legend(loc='upper right', frameon=True, framealpha=0.85, fontsize=7.5)

    lags = [int(r['lag']) for r in acf_rows]
    acfs = [float(r['acf']) for r in acf_rows]
    ci = float(acf_rows[0]['acf_ci_half'])
    colors = [PALETTE['coral'] if abs(v) > ci else PALETTE['teal'] for v in acfs]
    ax2.bar(lags, acfs, color=colors, width=0.58, alpha=0.88)
    ax2.axhline(ci, color=PALETTE['slate'], ls='--', lw=0.9, label='95% white-noise CI')
    ax2.axhline(-ci, color=PALETTE['slate'], ls='--', lw=0.9)
    ax2.axhline(0, color='black', lw=0.6)
    ax2.set_title('(b) Clipped Return Autocorrelation (ACF)')
    ax2.set_xlabel('Lag (trading days)')
    ax2.set_ylabel('ACF')
    ax2.set_xticks(lags)
    ax2.legend(loc='upper right', frameon=True, framealpha=0.85, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig01_series_and_outliers.pdf')
    plt.close(fig)


def fig02_axis1_representation():
    rows = read_csv(ABL / 'axis1_representation.csv')
    models = ['Ridge', 'MLP', 'DLinear', 'LSTM', 'Transformer']
    reps = ['RawPrice', 'GlobalMinMax_0_300', 'WindowZScore_RevIN', 'Return_Unclipped', 'Return_Clipped_10pct']
    rep_labels = ['Raw Price', 'Global MinMax\n(Template)', 'Window Z-Score\n(RevIN)', 'Return\n(Unclipped)', 'Return\n(Clipped ±10%)']
    rep_colors = [PALETTE['coral'], PALETTE['amber'], PALETTE['purple'], PALETTE['teal'], PALETTE['navy']]

    lookup = {(r['model'], r['representation']): float(r['rolling_mape_pct']) for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.5), gridspec_kw={'width_ratios': [1.0, 1.15]})

    # Left: All 5 representations (log scale to show Raw/MinMax blowup cleanly)
    x = np.arange(len(models))
    w = 0.16
    for idx, (rep, lbl, col) in enumerate(zip(reps, rep_labels, rep_colors)):
        vals = [lookup[(m, rep)] for m in models]
        ax1.bar(x + (idx - 2) * w, vals, width=w, label=lbl, color=col, alpha=0.9)
    ax1.set_yscale('log')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylabel('Rolling MAPE (%, log scale)')
    ax1.set_title('(a) All 5 Representations (Log Scale)')
    ax1.legend(loc='upper left', fontsize=7.0, ncol=2, frameon=True, framealpha=0.85)

    # Right: Zoomed-in comparison of the 3 viable representations
    viable = reps[2:]
    v_labels = ['Window Z-Score (RevIN)', 'Return (Unclipped)', 'Return (Clipped ±10%)']
    v_colors = [PALETTE['purple'], PALETTE['teal'], PALETTE['navy']]
    w2 = 0.25
    for idx, (rep, lbl, col) in enumerate(zip(viable, v_labels, v_colors)):
        vals = [lookup[(m, rep)] for m in models]
        bars = ax2.bar(x + (idx - 1) * w2, vals, width=w2, label=lbl, color=col, alpha=0.9)
    ax2.axhline(1.8649, color=PALETTE['slate'], ls='--', lw=1.0, label='LastPrice (1.865%)')
    ax2.axhline(1.8432, color=PALETTE['coral'], ls=':', lw=1.2, label='V5 (1.843%)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylim(1.80, min(2.35, max(lookup[(m, r)] for m in models for r in viable) + 0.05))
    ax2.set_ylabel('Rolling MAPE (%)')
    ax2.set_title('(b) Zoom-In: Stationary Representations')
    ax2.legend(loc='upper right', fontsize=7.3, frameon=True, framealpha=0.85)

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig02_axis1_representation.pdf')
    plt.close(fig)


def fig03_axis2_loss():
    rows = read_csv(ABL / 'axis2_loss.csv')
    nn_models = ['DLinear', 'LSTM', 'Transformer']
    nn_losses = ['MSE (L2)', 'MAE (L1)', 'SmoothL1 (beta=0.5)', 'SmoothL1 (beta=1.0)', 'Direct MAPE']
    colors = [PALETTE['coral'], PALETTE['teal'], PALETTE['navy'], PALETTE['purple'], PALETTE['green']]
    lookup = {(r['model'], r['loss']): float(r['rolling_mape_pct']) for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={'width_ratios': [0.9, 1.3]})

    # Left: Traditional models (Linear & GBDT/XGBoost)
    gb_name = 'XGBoost' if any(r['model'] == 'XGBoost' for r in rows) else 'GBDT'
    trad_items = [
        ('Linear', ['MSE (Ridge)', 'Huber (Robust)', 'MAE (L1 Quantile)']),
        (gb_name, ['MSE (L2)', 'Huber', 'MAE (L1)']),
    ]
    x_pos = np.arange(2)
    w = 0.24
    lbls = ['L2 (MSE)', 'Huber (Robust)', 'L1 (MAE)']
    t_cols = [PALETTE['coral'], PALETTE['amber'], PALETTE['teal']]
    for k in range(3):
        vals = [lookup[(fam, ls[k])] for fam, ls in trad_items]
        ax1.bar(x_pos + (k - 1) * w, vals, width=w, color=t_cols[k], label=lbls[k], alpha=0.9)
    ax1.axhline(1.8649, color=PALETTE['slate'], ls='--', lw=1.0, label='LastPrice')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(['Linear (13 Ret)', f'{gb_name} (13 Ret)'])
    ymin = min(float(r['rolling_mape_pct']) for r in rows if r['model'] in ('Linear', gb_name)) - 0.015
    ymax = max(float(r['rolling_mape_pct']) for r in rows if r['model'] in ('Linear', gb_name)) + 0.015
    ax1.set_ylim(ymin, ymax)
    ax1.set_ylabel('Rolling MAPE (%)')
    ax1.set_title('(a) Traditional Models: L2 vs Robust vs L1')
    ax1.legend(loc='upper right', fontsize=7.5)

    # Right: Neural models across 5 losses
    x = np.arange(len(nn_models))
    w2 = 0.15
    for idx, (lname, col) in enumerate(zip(nn_losses, colors)):
        vals = [lookup[(m, lname)] for m in nn_models]
        ax2.bar(x + (idx - 2) * w2, vals, width=w2, color=col, label=lname, alpha=0.9)
    ax2.axhline(1.8649, color=PALETTE['slate'], ls='--', lw=1.0, label='LastPrice')
    ax2.axhline(1.8432, color=PALETTE['coral'], ls=':', lw=1.2, label='V5')
    ax2.set_xticks(x)
    ax2.set_xticklabels(nn_models)
    ymin2 = min(lookup[(m, l)] for m in nn_models for l in nn_losses) - 0.012
    ymax2 = max(lookup[(m, l)] for m in nn_models for l in nn_losses) + 0.015
    ax2.set_ylim(min(ymin2, 1.838), ymax2)
    ax2.set_ylabel('Rolling MAPE (%)')
    ax2.set_title('(b) Neural Models: Loss Alignment Ablation')
    ax2.legend(loc='upper right', fontsize=7.2, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig03_axis2_loss.pdf')
    plt.close(fig)


def fig04_axis3_lookback():
    rows = read_csv(ABL / 'axis3_lookback.csv')
    models = ['Ridge', 'GBDT_L1', 'DLinear', 'LSTM', 'Transformer']
    markers = ['o', 's', '^', 'D', 'v']
    colors = [PALETTE['slate'], PALETTE['amber'], PALETTE['green'], PALETTE['teal'], PALETTE['navy']]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.4))
    for m, mk, col in zip(models, markers, colors):
        sub = sorted([r for r in rows if r['model'] == m], key=lambda r: int(r['lookback_returns']))
        ks = [int(r['lookback_returns']) for r in sub]
        rmape = [float(r['rolling_mape_pct']) for r in sub]
        pmape = [float(r['replay_mape_pct']) for r in sub]
        ax1.plot(ks, rmape, marker=mk, color=col, lw=1.6, ms=5, label=m)
        ax2.plot(ks, pmape, marker=mk, color=col, lw=1.6, ms=5, label=m)

    ax1.axhline(1.8649, color='black', ls='--', lw=0.9, label='LastPrice')
    ax1.axhline(1.8432, color=PALETTE['coral'], ls=':', lw=1.3, label='V5')
    ax1.set_title('(a) 8-Fold Rolling MAPE vs Lookback Horizon')
    ax1.set_xlabel('Number of daily returns fed (k)')
    ax1.set_ylabel('Rolling MAPE (%)')
    ax1.set_xticks([1, 2, 3, 5, 7, 10, 13])
    ax1.legend(loc='best', fontsize=7.4, ncol=2)

    ax2.axhline(2.4994, color='black', ls='--', lw=0.9, label='LastPrice')
    ax2.axhline(2.4798, color=PALETTE['coral'], ls=':', lw=1.3, label='V5')
    ax2.set_title('(b) Replay Holdout MAPE vs Lookback Horizon')
    ax2.set_xlabel('Number of daily returns fed (k)')
    ax2.set_ylabel('Replay MAPE (%)')
    ax2.set_xticks([1, 2, 3, 5, 7, 10, 13])
    ax2.legend(loc='best', fontsize=7.4, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig04_axis3_lookback.pdf')
    plt.close(fig)


def fig05_axis4_v5_ablation():
    comp = read_csv(ABL / 'axis4_v5_components.csv')
    g_jump = read_csv(ABL / 'axis4_v5_grid_jump.csv')
    g_swing = read_csv(ABL / 'axis4_v5_grid_swing.csv')

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.5, 3.5), gridspec_kw={'width_ratios': [1.25, 1.0, 1.0]})

    # Left: Component-wise horizontal bar chart
    names = [r['variant'].split('_', 1)[1].replace('_', ' ') for r in comp]
    vals = [float(r['rolling_mape_pct']) for r in comp]
    cols = [PALETTE['coral'] if 'Full V5' in n else (PALETTE['slate'] if 'LastPrice' in n else PALETTE['teal']) for n in names]
    y_pos = np.arange(len(names))
    ax1.barh(y_pos, vals, color=cols, height=0.65, alpha=0.9)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(min(vals) - 0.006, max(vals) + 0.008)
    for y, v in zip(y_pos, vals):
        ax1.text(v + 0.0005, y, f'{v:.4f}%', va='center', fontsize=7.2)
    ax1.set_xlabel('Rolling MAPE (%)')
    ax1.set_title('(a) V5 Component Ablation')

    # Middle: Jump 2D heatmap (tau_jump x m_jump at mu_jump=0.035)
    sub_j = [r for r in g_jump if abs(float(r['mu_jump']) - 0.035) < 1e-6]
    taus_j = sorted(set(float(r['tau_jump']) for r in sub_j))
    ms_j = sorted(set(float(r['m_jump']) for r in sub_j))
    mat_j = np.zeros((len(taus_j), len(ms_j)))
    for r in sub_j:
        mat_j[taus_j.index(float(r['tau_jump'])), ms_j.index(float(r['m_jump']))] = float(r['rolling_mape_pct'])
    im1 = ax2.imshow(mat_j, cmap='YlGnBu_r', aspect='auto')
    ax2.set_xticks(range(len(ms_j)))
    ax2.set_xticklabels([str(int(m)) for m in ms_j])
    ax2.set_yticks(range(len(taus_j)))
    ax2.set_yticklabels([f'{t*100:.1f}%' for t in taus_j])
    ax2.set_xlabel('Shrinkage pseudo-count $m_J$')
    ax2.set_ylabel('Jump threshold $\\tau_J$')
    ax2.set_title('(b) Jump Sensitivity ($\\mu_0=3.5\\%$)')
    ax2.grid(False)
    for r_i in range(len(taus_j)):
        for c_i in range(len(ms_j)):
            ax2.text(c_i, r_i, f'{mat_j[r_i, c_i]:.3f}', ha='center', va='center', fontsize=6.8,
                     color='white' if mat_j[r_i, c_i] < np.median(mat_j) else 'black')

    # Right: Swing 2D heatmap (tau_swing x m_swing)
    taus_s = sorted(set(float(r['tau_swing']) for r in g_swing))
    ms_s = sorted(set(float(r['m_swing']) for r in g_swing))
    mat_s = np.zeros((len(taus_s), len(ms_s)))
    for r in g_swing:
        mat_s[taus_s.index(float(r['tau_swing'])), ms_s.index(float(r['m_swing']))] = float(r['rolling_mape_pct'])
    im2 = ax3.imshow(mat_s, cmap='YlGnBu_r', aspect='auto')
    ax3.set_xticks(range(len(ms_s)))
    ax3.set_xticklabels([str(int(m)) for m in ms_s])
    ax3.set_yticks(range(len(taus_s)))
    ax3.set_yticklabels([f'{t*100:.0f}%' for t in taus_s])
    ax3.set_xlabel('Shrinkage constant $m_S$')
    ax3.set_ylabel('3-day swing threshold $\\tau_S$')
    ax3.set_title('(c) Swing Sensitivity')
    ax3.grid(False)
    for r_i in range(len(taus_s)):
        for c_i in range(len(ms_s)):
            ax3.text(c_i, r_i, f'{mat_s[r_i, c_i]:.3f}', ha='center', va='center', fontsize=6.5,
                     color='white' if mat_s[r_i, c_i] < np.median(mat_s) else 'black')

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig05_axis4_v5_ablation.pdf')
    plt.close(fig)


def fig06_axis5_capacity_and_tf():
    cap = read_csv(ABL / 'axis5_capacity.csv')
    tf = read_csv(ABL / 'axis5_transformer_ablation.csv')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.6), gridspec_kw={'width_ratios': [1.05, 1.15]})

    styles = [
        ('Transformer', 1, 'o-', PALETTE['navy'], 'Transformer (1L)'),
        ('Transformer', 2, 's--', PALETTE['coral'], 'Transformer (2L)'),
        ('LSTM', 1, '^-', PALETTE['teal'], 'LSTM (1L)'),
        ('LSTM', 2, 'D--', PALETTE['amber'], 'LSTM (2L)'),
    ]
    for m, nl, st, col, lbl in styles:
        sub = sorted([r for r in cap if r['model'] == m and int(r['num_layers']) == nl],
                     key=lambda r: int(r['params']))
        ps = [int(r['params']) for r in sub]
        mp = [float(r['rolling_mape_pct']) for r in sub]
        ax1.plot(ps, mp, st, color=col, lw=1.5, ms=4.8, label=lbl)
    ax1.set_xscale('log')
    ax1.axhline(1.8649, color='black', ls='--', lw=0.9, label='LastPrice')
    ax1.axhline(1.8432, color=PALETTE['green'], ls=':', lw=1.2, label='V5 (2 params)')
    ax1.set_xlabel('Parameter count (log scale)')
    ax1.set_ylabel('Rolling MAPE (%)')
    ax1.set_title('(a) Model Capacity Scaling (Overfitting Curve)')
    ax1.legend(loc='upper left', fontsize=7.3, ncol=2)

    # Right: Transformer internal component ablation
    base_val = float([r for r in tf if r['variant'] == 'Base_Transformer'][0]['rolling_mape_pct'])
    others = [r for r in tf if r['variant'] != 'Base_Transformer']
    others.sort(key=lambda r: float(r['rolling_mape_pct']))
    labels = [r['variant'].replace('_', ' ') for r in others]
    deltas = [float(r['rolling_mape_pct']) - base_val for r in others]
    cols = [PALETTE['teal'] if d < 0 else PALETTE['coral'] for d in deltas]
    y_pos = np.arange(len(labels))
    ax2.barh(y_pos, deltas, color=cols, height=0.65, alpha=0.88)
    ax2.axvline(0, color='black', lw=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlabel('$\Delta$ Rolling MAPE vs Base Transformer (pp)')
    ax2.set_title('(b) Transformer Structural & Input Ablation')

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig06_axis5_capacity_and_tf.pdf')
    plt.close(fig)


def fig07_axis5_attention():
    attn_path = ABL / 'axis5_attn_weights.csv'
    if not attn_path.exists():
        return
    rows = read_csv(attn_path)
    cols = [k for k in rows[0].keys() if k != 'query_lag']
    mat = np.array([[float(r[c]) for c in cols] for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.5), gridspec_kw={'width_ratios': [1.1, 1.0]})
    im = ax1.imshow(mat, cmap='Blues', aspect='auto')
    ax1.set_xticks(range(len(cols)))
    ax1.set_xticklabels(cols, rotation=45, ha='right', fontsize=7.5)
    ax1.set_yticks(range(len(cols)))
    ax1.set_yticklabels([r['query_lag'] for r in rows], fontsize=7.5)
    ax1.set_xlabel('Key lag position')
    ax1.set_ylabel('Query lag position')
    ax1.set_title('(a) Mean Self-Attention Matrix (3 Seeds)')
    ax1.grid(False)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # Last token attention weights (used for final prediction)
    last_w = mat[-1, :]
    bar_cols = [PALETTE['coral'] if i >= 10 else PALETTE['teal'] for i in range(len(cols))]
    ax2.bar(range(len(cols)), last_w, color=bar_cols, alpha=0.9)
    ax2.axhline(1.0 / 13.0, color=PALETTE['slate'], ls='--', lw=0.9, label='Uniform (1/13 = 0.077)')
    ax2.set_xticks(range(len(cols)))
    ax2.set_xticklabels(cols, rotation=45, ha='right', fontsize=7.8)
    ax2.set_xlabel('Historical return lag')
    ax2.set_ylabel('Attention weight from final token $t$')
    ax2.set_title('(b) Final-Token Attention Profile')
    ax2.legend(loc='upper left', fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig07_axis5_attention.pdf')
    plt.close(fig)


def fig08_axis6_ensemble():
    ens = read_csv(ABL / 'axis6_ensemble.csv')
    wts = read_csv(ABL / 'axis6_stacking_weights.csv')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.7), gridspec_kw={'width_ratios': [1.25, 1.0]})

    ens_sorted = sorted(ens, key=lambda r: float(r['rolling_mape_pct']))
    labels = [r['strategy'].replace('_', ' ') for r in ens_sorted]
    vals = [float(r['rolling_mape_pct']) for r in ens_sorted]
    cols = [PALETTE['navy'] if 'HardRoute' in l else (PALETTE['teal'] if 'SoftGate' in l else PALETTE['amber']) for l in labels]
    y_pos = np.arange(len(labels))
    ax1.barh(y_pos, vals, color=cols, height=0.68, alpha=0.9)
    ax1.axvline(1.8432, color=PALETTE['coral'], ls='--', lw=1.1, label='V5 alone (1.8432%)')
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7.6)
    ax1.invert_yaxis()
    ax1.set_xlim(min(vals) - 0.004, max(vals) + 0.006)
    ax1.set_xlabel('Rolling MAPE (%)')
    ax1.set_title('(a) Ensemble & Regime-Routing Comparison')
    ax1.legend(loc='lower right', fontsize=7.5)

    models = [r['model'] for r in wts]
    w_nnls = [float(r['nnls_weight']) for r in wts]
    w_ridge = [float(r['ridge_stack_weight']) for r in wts]
    x = np.arange(len(models))
    w = 0.35
    ax2.bar(x - w / 2, w_nnls, width=w, color=PALETTE['navy'], label='NNLS Stacking')
    ax2.bar(x + w / 2, w_ridge, width=w, color=PALETTE['teal'], label='Ridge Stacking')
    ax2.axhline(0, color='black', lw=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=35, ha='right', fontsize=8.0)
    ax2.set_ylabel('Learned Meta-Weight')
    ax2.set_title('(b) Meta-Learner Weights (8 Rolling Folds)')
    ax2.legend(loc='upper right', fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig08_axis6_ensemble.pdf')
    plt.close(fig)


def fig09_axis7_validation():
    leak = read_csv(ABL / 'axis7_leakage.csv')
    win = read_csv(ABL / 'axis7_window_strategy.csv')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.5))

    # Left: Chronological vs Leaky Random Shuffle
    models = ['LastPrice', 'OLS_RawPrice', 'Ridge_31F', 'RF_31F', 'GBDT_31F', 'RF_RawPrice']
    lookup = {(r['split'], r['model']): float(r['mape_pct']) for r in leak}
    x = np.arange(len(models))
    w = 0.35
    v_ch = [lookup[('Chronological_80_20', m)] for m in models]
    v_rd = [lookup[('RandomShuffle_80_20_LEAKY', m)] for m in models]
    ax1.bar(x - w / 2, v_ch, width=w, color=PALETTE['navy'], label='Chronological 80/20 (Valid)')
    ax1.bar(x + w / 2, v_rd, width=w, color=PALETTE['coral'], label='Random Shuffle 80/20 (Leaky)')
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace('_', '\n') for m in models], fontsize=7.6)
    ax1.set_ylabel('Test MAPE (%)')
    ax1.set_title('(a) Overlapping-Window Data Leakage Audit')
    ax1.legend(loc='upper left', fontsize=7.6)

    # Right: Expanding vs Sliding Window
    strats = ['Sliding_200', 'Sliding_400', 'Sliding_600', 'Sliding_800', 'Expanding']
    s_labels = ['Slide 200', 'Slide 400', 'Slide 600', 'Slide 800', 'Expanding']
    m_list = [('V5', 'o-', PALETTE['coral']), ('Transformer', 's-', PALETTE['navy']),
              ('DLinear', '^-', PALETTE['green']), ('Ridge', 'D-', PALETTE['slate'])]
    for m, st, col in m_list:
        sub = {r['window_strategy']: float(r['rolling_mape_pct']) for r in win if r['model'] == m}
        ax2.plot(range(len(strats)), [sub[s] for s in strats], st, color=col, lw=1.6, ms=5, label=m)
    ax2.axhline(1.8649, color='black', ls='--', lw=0.9, label='LastPrice')
    ax2.set_xticks(range(len(strats)))
    ax2.set_xticklabels(s_labels)
    ax2.set_ylabel('Rolling MAPE (%)')
    ax2.set_title('(b) Expanding vs Fixed Sliding Training Window')
    ax2.legend(loc='best', fontsize=7.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig09_axis7_validation.pdf')
    plt.close(fig)


def fig10_overall_ranking():
    orig = read_csv(BASE / 'summary.csv')
    extra = read_csv(ABL / 'axis5_baselines.csv')
    items = [(r['model'], float(r['rolling_mape_pct']), float(r['replay_mape_pct'])) for r in orig]
    for r in extra:
        items.append((r['model'], float(r['rolling_mape_pct']), float(r['replay_mape_pct'])))
    items.sort(key=lambda x: x[1])

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    labels = [x[0] for x in items]
    vals = [x[1] for x in items]
    cols = []
    for l in labels:
        if l in ('Hybrid', 'V5'):
            cols.append(PALETTE['coral'])
        elif l == 'LastPrice':
            cols.append(PALETTE['slate'])
        elif l in ('Transformer', 'LSTM', 'GRU', 'TCN', 'DLinear', 'NLinear', 'MLP', 'CNN1D'):
            cols.append(PALETTE['navy'])
        else:
            cols.append(PALETTE['teal'])
    y = np.arange(len(labels))
    ax.barh(y, vals, color=cols, height=0.68, alpha=0.9)
    ax.axvline(1.8649, color='black', ls='--', lw=0.9, label='LastPrice baseline (1.8649%)')
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(min(vals) - 0.01, min(max(vals) + 0.025, 2.25))
    for yi, vi in zip(y, vals):
        ax.text(min(vi, 2.22) + 0.002, yi, f'{vi:.4f}%', va='center', fontsize=7.3)
    ax.set_xlabel('8-Fold Expanding-Window Rolling MAPE (%)')
    ax.set_title('Overall Comparison Across 20 Models (Classical, ML, Deep Time-Series & Conditional Hybrid)')
    ax.legend(loc='lower right', fontsize=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig10_overall_ranking.pdf')
    plt.close(fig)


def main():
    fig01_series_and_outliers()
    fig02_axis1_representation()
    fig03_axis2_loss()
    fig04_axis3_lookback()
    fig05_axis4_v5_ablation()
    fig06_axis5_capacity_and_tf()
    fig07_axis5_attention()
    fig08_axis6_ensemble()
    fig09_axis7_validation()
    fig10_overall_ranking()
    print('All 10 figures generated in', FIG_DIR)


if __name__ == '__main__':
    main()
