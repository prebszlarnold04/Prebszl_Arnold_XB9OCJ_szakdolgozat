"""
hybrid_oof.py - H0: a sűrű (D) és egy olcsó ág (F2, F1 vagy I4) késői fúziója tanítás nélkül,
a már kész out-of-fold predikciókból.

Miért lehet tanítás nélkül: az egységes protokoll miatt azonos seednél minden ág ugyanazt a
fold-felosztást és ugyanazt a belső validációs halmazt kapja, így a két ág OOF-sorai ablakról
ablakra összeilleszthetők (a szkript ezt ellenőrzi: Filename és Fold egyezés).

Vizsgált kombinációk (seedenként, majd átlag ± szórás a seedek között):
  * D és az olcsó ág önmagában (viszonyítás; ugyanazzal a metrikakóddal újraszámolva)
  * átlag-fúzió: zónánként (p_D + p_olcsó) / 2. Költség: D + olcsó ág.
  * kaszkád: az olcsó ág jelenetpontszáma (a zónavalószínűségek maximuma) kapuz. Ha p < t, az
    ablakot üresnek tekintjük, és az olcsó ág zónavalószínűségei maradnak (a D nem fut); ha
    p >= t, a D zónavalószínűségei lépnek érvénybe. Várható költség: olcsó ág + (átengedett
    arány) x D.
    A t küszöböt foldonként az olcsó ág belső validációs predikcióiból választjuk
    (val_predictions_fold<k>.csv), a tesztfold címkéi nélkül: t = a validációs élő ablakok
    pontszámainak (1 - r) kvantilise, vagyis a validáción az élő ablakok r hányada átjut.
    r értékei: 1,0; 0,99; 0,95; 0,90 (--recall-targets). Szivárgásmentes működési pont.
  * kaszkád-görbe: rögzített t rácson (0..1) az átengedett arány és a metrikák (csak leíró, a
    görbéből működési pontot választani a tesztadat felhasználását jelentené).
  * komplementaritás: zóna-ablak cellánként, a 0,5-ös küszöbbel: a D hibáinak hány százalékát
    találja el az olcsó ág, a közös hibák aránya, a hibák korrelációja (phi), és az "orákulum"
    pontosság (ha bármelyik ág helyes, helyesnek számít; elérhetetlen felső korlát).

Előre rögzített döntési szabály a H1-re (a H1 tanítása akkor indokolt):
  az átlag-fúzió seedenkénti (párosított) javulása a D-hez képest a mikro-F1-ben vagy a
  kiegyensúlyozott lokalizációban (a) átlagban nagyobb, mint a D seedek közötti szórása, és
  (b) legalább 4 seedből 4-ben pozitív (5 seednél).
  Ha egyik sem teljesül, a két ág ugyanazokat az ablakokat téveszti el, és a modellen belüli
  fúziótól (H1) sem várható érdemi javulás.

A sűrű térképek előállítása (nyalábformálás, légzéssáv-számítás) a költségben nem szerepel,
mert a D és a ritka ág (a CFAR is ezekből a térképekből dolgozik) egyaránt igényli.

Használat:
  python hybrid_oof.py --root runs/exp                       # D + F2 (alap)
  python hybrid_oof.py --root runs/exp --cheap F2,I4,F1      # több olcsó ág
Kimenet (<root>/_hybrid/):
  h0_by_seed.csv, h0_summary.csv, h0_summary.md, h0_complementarity.csv, h0_curve.csv,
  h0_decision.md, h0_tradeoff.png (16 cm széles, 300 dpi)
"""
import os
import json
import glob
import argparse
import numpy as np
import pandas as pd

import exp_metrics as em

RECALL_TARGETS = [1.0, 0.99, 0.95, 0.90]
MAIN = [('micro_f1', 'Mikro-F1'), ('macro_recall', 'Makro-recall'), ('micro_specificity', 'Specificitás'),
        ('localization_balanced', 'Lokalizáció (kiegyens.)'), ('scene_auroc_living_vs_not', 'Jelenet-AUROC'),
        ('fp_rate_object_max', 'Max. tárgy-FP')]
COLORS = {0: '#2a78d6', 1: '#eb6834', 2: '#1baf7a'}      # a kategóriás színpaletta első három színe
MARKERS = {0: 'o', 1: 's', 2: '^'}


# --- beolvasás ---
def complete_seeds(root, arm):
    out = {}
    for sp in glob.glob(os.path.join(root, arm, '*', 'summary.json')):
        d = os.path.dirname(sp)
        try:
            s = json.load(open(sp))
        except json.JSONDecodeError:
            continue
        if s.get('status') == 'complete' and os.path.exists(os.path.join(d, 'oof_predictions.csv')):
            out[int(s.get('seed', os.path.basename(d)))] = d
    return out


def load_resources(root, arm):
    p = os.path.join(root, arm, 'resources.json')
    r = json.load(open(p)) if os.path.exists(p) else {}
    ms = r.get('cpu_ms_median', np.nan)
    ms = (ms if ms is not None else np.nan) + (r.get('cfar_ms_median') or 0.0)
    fl = r.get('flops', np.nan)
    return {'flops': float(fl) if fl is not None else np.nan, 'ms': float(ms)}


def zone_cols(df, seats):
    return [f'p_{s}' for s in seats]


def aligned(dense_oof, cheap_oof, seats):
    """Ablakonként összeilleszt; ellenőrzi, hogy a két ág ugyanazon a felosztáson futott."""
    a = pd.read_csv(dense_oof)
    b = pd.read_csv(cheap_oof)
    m = a.merge(b[['Filename', 'Fold'] + zone_cols(b, seats)], on='Filename', how='inner',
                suffixes=('', '_c'))
    if len(m) != len(a) or len(m) != len(b):
        raise SystemExit(f'eltérő ablakhalmaz: {dense_oof} ({len(a)}) vs {cheap_oof} ({len(b)}), '
                         f'közös {len(m)}')
    if (m['Fold'] != m['Fold_c']).any():
        raise SystemExit(f'eltérő fold-felosztás: {dense_oof} vs {cheap_oof}. A két ág nem ugyanazon a '
                         f'protokollon futott (fold_seed?), a késői fúzió nem értelmezhető.')
    pd_ = m[zone_cols(m, seats)].to_numpy(float)
    pc = m[[f'{c}_c' for c in zone_cols(m, seats)]].to_numpy(float)
    base = m.drop(columns=['Fold_c'] + [f'{c}_c' for c in zone_cols(m, seats)])
    return base, pd_, pc


def gate_thresholds(cheap_dir, folds, seats, targets):
    """Foldonként a kapuküszöb az olcsó ág belső validációs predikcióiból (tesztcímke nélkül)."""
    th = {}
    for k in folds:
        vp = os.path.join(cheap_dir, f'val_predictions_fold{k}.csv')
        if not os.path.exists(vp):
            raise SystemExit(f'hiányzik: {vp} (a kaszkád küszöbéhez az olcsó ág validációs predikciói kellenek)')
        v = pd.read_csv(vp)
        live = v[[f'Live_{s}' for s in seats]].to_numpy().max(1) > 0
        sc = v[zone_cols(v, seats)].to_numpy(float).max(1)
        for r in targets:
            if not live.any():
                th[(k, r)] = 0.0
            elif r >= 1.0:
                th[(k, r)] = float(sc[live].min())
            else:
                th[(k, r)] = float(np.quantile(sc[live], 1.0 - r, method='lower'))
    return th


def frame_with(base, probs, seats):
    f = base.copy()
    for i, s in enumerate(seats):
        f[f'p_{s}'] = probs[:, i]
    f['p_scene'] = probs.max(1)
    return f


def metrics(base, probs, seats, thr):
    _, g = em.all_metrics(frame_with(base, probs, seats), thr, seats)
    return g


def complementarity(base, pd_, pc, seats, thr):
    y = base[[f'Live_{s}' for s in seats]].to_numpy() > 0
    wd = (pd_ >= thr) != y
    wc = (pc >= thr) != y
    n = wd.size
    phi = np.corrcoef(wd.ravel().astype(float), wc.ravel().astype(float))[0, 1] \
        if wd.any() and wc.any() and not wd.all() and not wc.all() else np.nan
    ys = y.any(1)
    wds = (pd_.max(1) >= thr) != ys
    wcs = (pc.max(1) >= thr) != ys
    return {'cells': int(n), 'err_dense': float(wd.mean()), 'err_cheap': float(wc.mean()),
            'err_both': float((wd & wc).mean()),
            'cheap_right_when_dense_wrong': float((~wc[wd]).mean()) if wd.any() else np.nan,
            'oracle_micro_acc': float(1.0 - (wd & wc).mean()), 'dense_micro_acc': float(1.0 - wd.mean()),
            'error_phi': float(phi),
            'scene_err_dense': float(wds.mean()), 'scene_err_both': float((wds & wcs).mean()),
            'scene_cheap_right_when_dense_wrong': float((~wcs[wds]).mean()) if wds.any() else np.nan}


# --- fő számítás ---
def run(root, dense='D', cheap_arms=('F2',), thr=0.5, targets=RECALL_TARGETS, grid=None, out=None):
    out = out or os.path.join(root, '_hybrid')
    os.makedirs(out, exist_ok=True)
    grid = np.round(np.linspace(0, 1, 41), 4) if grid is None else grid
    dseeds = complete_seeds(root, dense)
    if not dseeds:
        raise SystemExit(f'nincs kész {dense} futás itt: {root}')
    res_d = load_resources(root, dense)
    rows, comp_rows, curve_rows = [], [], []
    for cheap in cheap_arms:
        cseeds = complete_seeds(root, cheap)
        seeds = sorted(set(dseeds) & set(cseeds))
        if not seeds:
            print(f'[!] {cheap}: nincs közös kész seed a(z) {dense} ággal, kihagyva')
            continue
        res_c = load_resources(root, cheap)
        pair = f'{dense}+{cheap}'
        for s in seeds:
            seats = em.seats_from_columns(pd.read_csv(os.path.join(dseeds[s], 'oof_predictions.csv'), nrows=1))
            base, pd_, pc = aligned(os.path.join(dseeds[s], 'oof_predictions.csv'),
                                    os.path.join(cseeds[s], 'oof_predictions.csv'), seats)
            folds = sorted(base['Fold'].unique())

            def add(method, probs, pass_frac, flops, ms, **extra):
                rows.append({'pair': pair, 'cheap': cheap, 'method': method, 'seed': s,
                             'pass_frac': pass_frac, 'exp_flops': flops, 'exp_ms': ms,
                             **extra, **metrics(base, probs, seats, thr)})
            add(dense, pd_, 1.0, res_d['flops'], res_d['ms'])
            add(cheap, pc, 0.0, res_c['flops'], res_c['ms'])
            add('átlag-fúzió', (pd_ + pc) / 2, 1.0, res_d['flops'] + res_c['flops'], res_d['ms'] + res_c['ms'])

            ths = gate_thresholds(cseeds[s], folds, seats, targets)
            sc_c = pc.max(1)
            for r in targets:
                t_row = base['Fold'].map(lambda k: ths[(k, r)]).to_numpy(float)
                gate = sc_c >= t_row
                probs = np.where(gate[:, None], pd_, pc)
                pf = float(gate.mean())
                add(f'kaszkád r={r:g}', probs, pf, res_c['flops'] + pf * res_d['flops'],
                    res_c['ms'] + pf * res_d['ms'], recall_target=r,
                    gate_t_mean=float(np.mean([ths[(k, r)] for k in folds])))
            for t in grid:
                gate = sc_c >= t
                probs = np.where(gate[:, None], pd_, pc)
                pf = float(gate.mean())
                g = metrics(base, probs, seats, thr)
                curve_rows.append({'pair': pair, 'cheap': cheap, 'seed': s, 't': float(t), 'pass_frac': pf,
                                   'exp_flops': res_c['flops'] + pf * res_d['flops'],
                                   'exp_ms': res_c['ms'] + pf * res_d['ms'],
                                   **{k: g.get(k) for k, _ in MAIN}})
            comp_rows.append({'pair': pair, 'seed': s, **complementarity(base, pd_, pc, seats, thr)})

    if not rows:
        raise SystemExit('nincs értékelhető ágpár')
    by_seed = pd.DataFrame(rows)
    by_seed.to_csv(os.path.join(out, 'h0_by_seed.csv'), index=False)
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(os.path.join(out, 'h0_complementarity.csv'), index=False)
    curve = pd.DataFrame(curve_rows)
    curve_mean = curve.groupby(['pair', 'cheap', 't'], sort=False).mean(numeric_only=True).reset_index() \
        .drop(columns=['seed'])
    curve_mean.to_csv(os.path.join(out, 'h0_curve.csv'), index=False)

    summ = summarize(by_seed, res_d)
    summ.to_csv(os.path.join(out, 'h0_summary.csv'), index=False)
    write_markdown(summ, comp, os.path.join(out, 'h0_summary.md'), thr)
    dec = decision(by_seed, dense)
    with open(os.path.join(out, 'h0_decision.md'), 'w') as f:
        f.write(dec)
    try:
        plot(by_seed, curve_mean, res_d, dense, os.path.join(out, 'h0_tradeoff.png'))
    except Exception as e:                                          # pragma: no cover
        print(f'[!] ábra nem készült: {e}')
    print(open(os.path.join(out, 'h0_summary.md')).read())
    print(dec)
    print(f'[+] {out}')
    return by_seed, summ, comp, curve_mean


def summarize(by_seed, res_d):
    keys = [k for k, _ in MAIN] + ['pass_frac', 'exp_flops', 'exp_ms']
    rows = []
    for (pair, method), g in by_seed.groupby(['pair', 'method'], sort=False):
        r = {'pair': pair, 'method': method, 'n_seeds': len(g)}
        for k in keys:
            v = pd.to_numeric(g[k], errors='coerce')
            r[f'{k}_mean'] = float(v.mean())
            r[f'{k}_std'] = float(v.std(ddof=1)) if v.notna().sum() > 1 else np.nan
        r['rel_flops'] = r['exp_flops_mean'] / res_d['flops'] if res_d['flops'] else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def _f(m, s=None, nd=3):
    if m is None or not np.isfinite(m):
        return '–'
    t = f'{m:.{nd}f}' + ('' if s is None or not np.isfinite(s) else f' ± {s:.{nd}f}')
    return t.replace('.', ',')


def write_markdown(summ, comp, path, thr):
    head = ['Pár', 'Módszer', 'n'] + [h for _, h in MAIN] + ['D-n átengedett ablak', 'Várható FLOPs (D = 1)',
                                                            'Várható idő (CPU, ms)']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join(['---'] * len(head)) + '|']
    for _, r in summ.iterrows():
        cells = [r['pair'], r['method'].replace('.', ','), str(r['n_seeds'])]
        cells += [_f(r[f'{k}_mean'], r[f'{k}_std']) for k, _ in MAIN]
        cells += [_f(100 * r['pass_frac_mean'], 100 * r['pass_frac_std'] if np.isfinite(r['pass_frac_std']) else None, 1) + ' %',
                  _f(r['rel_flops'], None, 3), _f(r['exp_ms_mean'], None, 2)]
        lines.append('| ' + ' | '.join(cells) + ' |')
    thr_txt = f'{thr:g}'.replace('.', ',')
    lines += ['', f'Átlag ± szórás a seedek között (seedenként számolt OOF-metrikák, küszöb {thr_txt}).',
              'Kaszkád r: a kapuküszöb foldonként az olcsó ág belső validációs predikcióiból, úgy, hogy a '
              'validációs élő ablakok r hányada a D-hez jusson (tesztcímke nélkül).',
              'A költségben a sűrű térképek előállítása nem szerepel (a sűrű és a ritka ág egyaránt igényli); '
              'a pontfelhős ágak ideje a CFAR-kinyerést is tartalmazza.', '',
              '**Komplementaritás** (zóna-ablak cellák, küszöb 0,5; átlag ± szórás a seedek között)', '',
              '| Pár | D hibaaránya | Közös hiba | Az olcsó ág helyes, ahol a D téved | Orákulum pontosság '
              '(felső korlát) | D pontosság | Hibakorreláció (phi) |',
              '|---|---|---|---|---|---|---|']
    for pair, g in comp.groupby('pair', sort=False):
        def ms(c):
            return _f(g[c].mean(), g[c].std(ddof=1) if len(g) > 1 else None)
        lines.append(f"| {pair} | {ms('err_dense')} | {ms('err_both')} | {ms('cheap_right_when_dense_wrong')} | "
                     f"{ms('oracle_micro_acc')} | {ms('dense_micro_acc')} | {ms('error_phi')} |")
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def decision(by_seed, dense):
    out = ['# H0 -> H1 döntés (előre rögzített szabály)', '',
           'A H1 tanítása akkor indokolt, ha az átlag-fúzió párosított javulása a D-hez képest a mikro-F1-ben '
           'vagy a kiegyensúlyozott lokalizációban (a) átlagban nagyobb, mint a D seedek közötti szórása, és '
           '(b) a seedek legalább 80%-ában pozitív.', '']
    any_yes = False
    for pair, g in by_seed.groupby('pair', sort=False):
        d = g[g['method'] == dense].set_index('seed')
        f = g[g['method'] == 'átlag-fúzió'].set_index('seed')
        seeds = sorted(set(d.index) & set(f.index))
        if len(seeds) < 2:
            out.append(f'* {pair}: csak {len(seeds)} közös seed, a szórás nem becsülhető; a döntéshez '
                       f'mind az 5 seed kell.')
        for k, name in [('micro_f1', 'mikro-F1'), ('localization_balanced', 'lokalizáció (kiegyens.)')]:
            delta = (f.loc[seeds, k] - d.loc[seeds, k]).to_numpy(float)
            sd = float(d.loc[seeds, k].std(ddof=1)) if len(seeds) > 1 else np.nan
            npos = int((delta > 0).sum())
            ok = len(seeds) >= 2 and np.isfinite(sd) and delta.mean() > sd and npos >= int(np.ceil(0.8 * len(seeds)))
            any_yes |= bool(ok)
            out.append(f'* {pair}, {name}: párosított javulás {_f(delta.mean())} (seedenként '
                       f'{", ".join(_f(x) for x in delta)}), a D szórása {_f(sd)}, pozitív {npos}/{len(seeds)} '
                       f'-> {"TELJESÜL" if ok else "nem teljesül"}')
    out += ['', '**Döntés:** ' + ('a H1 tanítása indokolt (legalább egy feltétel teljesül).' if any_yes else
                                   'a H1 tanítása nem indokolt; a dolgozatban kitekintésként, a H0 eredményére '
                                   'hivatkozva szerepeljen.'), '']
    return '\n'.join(out)


def plot(by_seed, curve, res_d, dense, path, width_cm=16.0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    comma = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))
    n_seeds = int(by_seed['seed'].nunique())
    use_flops = bool(np.isfinite(res_d['flops']) and res_d['flops'] > 0)
    norm = res_d['flops'] if use_flops else 1.0

    def xval(df):
        return (df['exp_flops'] / norm) if use_flops else df['pass_frac']
    plt.rcParams.update({'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.edgecolor': '#52514e',
                         'axes.linewidth': 0.6, 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
    w = width_cm / 2.54
    fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.42), constrained_layout=True)
    panels = [('micro_f1', 'Mikro-F1'), ('localization_balanced', 'Lokalizáció (kiegyensúlyozott)')]
    pairs = list(dict.fromkeys(curve['pair']))
    for ax, (k, title) in zip(axes, panels):
        ax.grid(True, color='#e4e3df', linewidth=0.5)
        ax.set_axisbelow(True)
        for j, pair in enumerate(pairs):
            c = curve[curve['pair'] == pair].sort_values('pass_frac')
            col = COLORS.get(j, '#52514e')
            ax.plot(100 * xval(c), c[k], color=col, linewidth=1.4)
            g = by_seed[by_seed['pair'] == pair]
            ops = g[g['method'].str.startswith('kaszkád')].groupby('method', sort=False)[
                ['exp_flops', 'pass_frac', k]].mean()
            ax.scatter(100 * xval(ops), ops[k], s=22, marker=MARKERS.get(j, 'o'), color=col,
                       edgecolor='#fcfcfb', linewidth=0.8, zorder=3)
            fu = g[g['method'] == 'átlag-fúzió'][['exp_flops', 'pass_frac', k]].mean()
            ax.scatter(100 * (fu['exp_flops'] / norm if use_flops else 1.0), fu[k], s=30,
                       marker=MARKERS.get(j, 'o'), facecolor='none', edgecolor=col, linewidth=1.1, zorder=3)
        dref = by_seed[by_seed['method'] == dense][k].mean()
        ax.scatter([100], [dref], s=46, marker='*', color='#0b0b0b', zorder=4)
        ax.annotate(dense, (100, dref), textcoords='offset points', xytext=(-4, 5), ha='right',
                    fontsize=7, color='#0b0b0b')
        ax.set_title(title, pad=3)
        ax.set_xlabel('várható számítás a D-hez képest (%)' if use_flops else 'a D-n átengedett ablakok (%)')
        ax.xaxis.set_major_formatter(comma)
        ax.yaxis.set_major_formatter(comma)
        ax.set_xlim(-3, 106 if not use_flops else max(106, 100 * float(curve['exp_flops'].max() / norm) + 6))
    axes[0].set_ylabel(f'érték ({n_seeds} seed átlaga)')
    handles = [Line2D([], [], color=COLORS.get(j, '#52514e'), lw=1.4, label=f'{p}: kaszkád, t-rács')
               for j, p in enumerate(pairs)]
    handles += [Line2D([], [], ls='none', marker='o', mfc='#52514e', mec='#fcfcfb', ms=5,
                       label='kaszkád, validáción választott t'),
                Line2D([], [], ls='none', marker='o', mfc='none', mec='#52514e', ms=5, label='átlag-fúzió'),
                Line2D([], [], ls='none', marker='*', color='#0b0b0b', ms=7, label=f'{dense} önmagában')]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False, fontsize=6.5)
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='runs/exp')
    ap.add_argument('--dense', default='D')
    ap.add_argument('--cheap', default='F2', help='vesszős lista, pl. F2,I4,F1')
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--recall-targets', default=','.join(str(r) for r in RECALL_TARGETS))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    run(a.root, a.dense, [c.strip() for c in a.cheap.split(',') if c.strip()], a.threshold,
        [float(x) for x in a.recall_targets.split(',')], out=a.out)


if __name__ == '__main__':
    main()
