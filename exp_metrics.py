"""
exp_metrics.py - önálló (torch és label_parser nélküli) metrikák az OOF-predikciókból.

A definíciók megegyeznek a train_cpd.zone_report / localization_accuracy definícióival
(tests/test_protocol.py ellenőrzi), így az aggregate_results.py bármely gépen, csak a
CSV-kből újraszámolja ugyanazokat a számokat. Kiegészítés: jelenetszintű metrikák (az A ág
és minden más ág közös nyelve): AUROC, érzékenység, specificitás, F1, téves riasztási arány
tárgyas/bábus és üres jeleneteken.
"""
import numpy as np
import pandas as pd

NONLIVING = {'dummy', 'object', 'child_seat', 'd', 'o', 'c', '2', '3', '4'}


def seats_from_columns(df):
    return [c[len('Live_'):] for c in df.columns if c.startswith('Live_')]


def object_matrix(df, seats):
    cols = [f'Seat_{s}' for s in seats]
    if not all(c in df.columns for c in cols):
        return np.zeros((len(df), len(seats)), bool)
    out = np.zeros((len(df), len(seats)), bool)
    for i, c in enumerate(cols):
        v = df[c]
        if pd.api.types.is_numeric_dtype(v):
            out[:, i] = v.to_numpy() >= 2
        else:
            out[:, i] = v.astype(str).str.lower().isin(NONLIVING).to_numpy()
    return out


def _sd(a, b):
    return float(a) / float(b) if b else float('nan')


def _auroc(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(bool)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float('nan')


def zone_table(y, probs, obj, empty_car, thr=0.5, seats=None):
    y = y.astype(bool)
    pred = probs >= thr
    rows = []
    for i in range(y.shape[1]):
        yt, yp = y[:, i], pred[:, i]
        tp, fn = int((yt & yp).sum()), int((yt & ~yp).sum())
        fp, tn = int((~yt & yp).sum()), int((~yt & ~yp).sum())
        rec, spec = _sd(tp, tp + fn), _sd(tn, tn + fp)
        prec = _sd(tp, tp + fp) if (tp + fp) else 0.0
        rows.append({'zone': seats[i] if seats else i, 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
                     'pos_windows': int(yt.sum()),
                     'accuracy': _sd(tp + tn, tp + tn + fp + fn), 'recall': rec, 'precision': prec,
                     'f1': 0.0 if tp == 0 else _sd(2 * prec * rec, prec + rec),
                     'specificity': spec, 'balanced_acc': float(np.nanmean([rec, spec])),
                     'auroc': _auroc(yt, probs[:, i]),
                     'fp_rate_object': float(yp[obj[:, i]].mean()) if obj[:, i].any() else float('nan'),
                     'fp_rate_empty_car': float(yp[empty_car].mean()) if empty_car.any() else float('nan')})
    return pd.DataFrame(rows)


def localization(y, probs):
    single = y.sum(1) == 1
    if single.sum() == 0:
        return {'localization_acc': float('nan'), 'localization_balanced': float('nan'),
                'localization_majority_baseline': float('nan'), 'localization_n': 0}
    t, p = y[single].argmax(1), probs[single].argmax(1)
    counts = np.bincount(t, minlength=y.shape[1])
    per = [float((p[t == z] == z).mean()) if counts[z] else float('nan') for z in range(y.shape[1])]
    return {'localization_acc': float((p == t).mean()),
            'localization_majority_baseline': float(counts.max() / counts.sum()),
            'localization_balanced': float(np.nanmean(per)), 'localization_n': int(single.sum())}


def localization_matrix(y, probs, seats):
    single = y.sum(1) == 1
    m = np.zeros((len(seats), len(seats)), int)
    if single.any():
        for t, p in zip(y[single].argmax(1), probs[single].argmax(1)):
            m[t, p] += 1
    return pd.DataFrame(m, index=[f'true_{s}' for s in seats], columns=[f'pred_{s}' for s in seats])


def scene_metrics(y_any, p_scene, scene_class, thr=0.5):
    """Jelenetszintű (ablakonkénti) élő/nem élő döntés: van-e élő utas bárhol a járműben."""
    y_any = np.asarray(y_any).astype(bool)
    sc = np.asarray(scene_class).astype(str)
    pr = np.asarray(p_scene) >= thr
    tp, fn = int((y_any & pr).sum()), int((y_any & ~pr).sum())
    fp, tn = int((~y_any & pr).sum()), int((~y_any & ~pr).sum())
    sens, spec = _sd(tp, tp + fn), _sd(tn, tn + fp)
    prec = _sd(tp, tp + fp) if tp + fp else 0.0
    obj, emp = sc == 'Object', sc == 'Empty'
    return {'scene_auroc_living_vs_not': _auroc(y_any, p_scene),
            'scene_sensitivity': sens, 'scene_specificity': spec, 'scene_precision': prec,
            'scene_f1': 0.0 if tp == 0 else _sd(2 * prec * sens, prec + sens),
            'scene_far_object': float(pr[obj].mean()) if obj.any() else float('nan'),
            'scene_far_empty': float(pr[emp].mean()) if emp.any() else float('nan'),
            'scene_auroc_living_vs_object': _auroc(y_any[obj | y_any], np.asarray(p_scene)[obj | y_any])
            if obj.any() else float('nan'),
            'scene_n_living': int(y_any.sum()), 'scene_n_object': int(obj.sum()), 'scene_n_empty': int(emp.sum())}


def all_metrics(df, thr=0.5, seats=None, scene_only=False):
    """df: OOF-predikciós tábla (Live_*, Seat_*, Scene_Class, p_<zóna> és/vagy p_scene).
    Visszaad: (zónatábla vagy None, globális metrikák dict)."""
    seats = seats or seats_from_columns(df)
    y = df[[f'Live_{s}' for s in seats]].to_numpy(np.float32)
    y_any = y.max(1) > 0
    has_zone = (not scene_only) and all(f'p_{s}' in df.columns for s in seats) \
        and df[[f'p_{s}' for s in seats]].notna().all().all()
    p_scene = df['p_scene'].to_numpy() if 'p_scene' in df.columns else \
        df[[f'p_{s}' for s in seats]].to_numpy().max(1)
    out = scene_metrics(y_any, p_scene, df['Scene_Class'], thr)
    if not has_zone:
        return None, out
    probs = df[[f'p_{s}' for s in seats]].to_numpy(np.float32)
    obj = object_matrix(df, seats)
    empty_car = (df['Scene_Class'].astype(str) == 'Empty').to_numpy()
    t = zone_table(y, probs, obj, empty_car, thr, seats)
    tp, fp, fn, tn = (int(t[c].sum()) for c in ['TP', 'FP', 'FN', 'TN'])
    r, p_ = _sd(tp, tp + fn), (_sd(tp, tp + fp) if tp + fp else 0.0)
    out.update({'micro_accuracy': _sd(tp + tn, tp + tn + fp + fn), 'micro_recall': r, 'micro_precision': p_,
                'micro_f1': (2 * p_ * r / (p_ + r) if p_ + r else 0.0),
                'micro_specificity': _sd(tn, tn + fp),
                'micro_balanced_acc': (r + _sd(tn, tn + fp)) / 2,
                **{f'macro_{m}': float(t[m].mean()) for m in ['recall', 'precision', 'f1', 'accuracy', 'specificity']},
                'macro_auroc_all': float(t['auroc'].mean()),
                'trivial_all_empty_acc': float(1.0 - y.mean()),
                'fp_rate_object_max': float(np.nanmax(t['fp_rate_object'])) if t['fp_rate_object'].notna().any() else float('nan'),
                **localization(y, probs)})
    return t, out
