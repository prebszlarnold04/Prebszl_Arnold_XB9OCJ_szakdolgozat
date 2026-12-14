"""
plot_pointcloud_check.py - ellenőrző ábra a pontfelhő-kinyeréshez.

6-8 ablakon a CFAR-pontok a range-azimut térképen (háttér: a resp_power elevációra vett
maximuma, dB), a zónamaszkok körvonalával. A dolgozatba illeszthető méret: 16 cm széles,
300 dpi PNG (a szélesség pontosan 16 cm, nincs utólagos vágás).

Ablakválasztás (automatikus, ha nincs --files): egy-egy egyszemélyes, nyugalmi ablak minden
ülésre, egy kétszemélyes, egy csak tárgyas/bábus és egy üres ablak (összesen legfeljebb 8),
mindegyik a felvétel középső ablaka.

  python plot_pointcloud_check.py --npz-dir "<...>" --out pointcloud_check.png
  python plot_pointcloud_check.py --npz-dir "<...>" --files a_win_003.npz b_win_005.npz ...
"""
import os
import argparse
import numpy as np
import pandas as pd

from extract_pointcloud import load_store, RANGE_RES_M, RANGE_MIN_BIN, angle_deg

SEAT_COLORS = {'D': '#1f77b4', 'FP': '#2ca02c', 'RL': '#ff7f0e', 'RC': '#d62728', 'RR': '#17becf'}
STATE_HU = {'human': 'ember', 'dummy': 'bábu', 'object': 'tárgy', 'child_seat': 'gyerekülés'}


def pick_windows(df, seats, n_max=8):
    if 'Use' in df.columns:
        df = df[df['Use']]
    if 'N_Bad_Frames' in df.columns:
        df = df[df['N_Bad_Frames'] <= 4]
    picks = []

    def middle(sub):
        rec = sub['Recording'].iloc[0]
        r = sub[sub['Recording'] == rec].sort_values('Win_Idx' if 'Win_Idx' in sub.columns else 'Filename')
        return r.iloc[len(r) // 2]['Filename']
    beh = df['Behaviour'] if 'Behaviour' in df.columns else pd.Series('static', index=df.index)
    for s in seats:
        sub = df[(df[f'Live_{s}'] == 1) & (df['N_Human'] == 1) & (beh == 'static')]
        if len(sub):
            picks.append(middle(sub))
    two = df[df['N_Human'] == 2]
    if len(two):
        picks.append(middle(two))
    obj = df[df['Scene_Class'] == 'Object']
    if len(obj):
        picks.append(middle(obj))
    emp = df[df['Scene_Class'] == 'Empty']
    if len(emp):
        picks.append(middle(emp))
    return picks[:n_max]


def describe(row, seats):
    parts = []
    for s in seats:
        v = str(row.get(f'Seat_{s}', 'empty')).lower()
        if v in STATE_HU:
            parts.append(f'{s}: {STATE_HU[v]}')
    return ', '.join(parts) if parts else 'üres jármű'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz-dir', required=True)
    ap.add_argument('--pointcloud', default=None)
    ap.add_argument('--zone-map', default=None)
    ap.add_argument('--files', nargs='*', default=None)
    ap.add_argument('--out', default='pointcloud_check.png')
    ap.add_argument('--width-cm', type=float, default=16.0)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    df = pd.read_csv(os.path.join(a.npz_dir, 'labels_windows.csv'))
    store = load_store(a.pointcloud or os.path.join(a.npz_dir, 'pointcloud_k64.npz'))
    zm = np.load(a.zone_map or os.path.join(a.npz_dir, 'zone_map.npz'))
    masks = zm['masks']
    seats = [str(s) for s in zm['seats']] if 'seats' in zm.files else list(SEAT_COLORS)
    files = a.files or pick_windows(df, seats)
    n = len(files)
    ncol = 4 if n > 4 else n
    nrow = int(np.ceil(n / ncol))
    w_in = a.width_cm / 2.54
    plt.rcParams.update({'font.size': 7, 'axes.titlesize': 6.5, 'axes.labelsize': 7,
                         'xtick.labelsize': 6, 'ytick.labelsize': 6})
    fig, axes = plt.subplots(nrow, ncol, figsize=(w_in, w_in * 0.40 * nrow + 0.45), squeeze=False,
                             constrained_layout=True)
    R, EL, AZ = masks.shape[1:]
    rng_m = (np.arange(R) + RANGE_MIN_BIN) * RANGE_RES_M
    az_deg = angle_deg(np.arange(AZ), AZ)
    im = None
    for ax, f in zip(axes.ravel(), files):
        row = df[df['Filename'] == f].iloc[0]
        with np.load(os.path.join(a.npz_dir, f)) as d:
            rp = d['resp_power'].astype(np.float32)
        bg = rp.max(axis=1)                                         # (R, AZ)
        im = ax.imshow(bg, origin='lower', aspect='auto', cmap='magma', interpolation='nearest',
                       extent=(-0.5, AZ - 0.5, -0.5, R - 0.5))
        for zi, s in enumerate(seats):
            m = masks[zi].max(axis=1) > 0
            if m.any():
                lw = 1.4 if row.get(f'Live_{s}', 0) == 1 else 0.7
                ax.contour(np.arange(AZ), np.arange(R), m.astype(float), levels=[0.5],
                           colors=[SEAT_COLORS.get(s, 'w')], linewidths=lw)
        j = store['index'][f]
        v = store['valid'][j]
        ix = store['idx'][j][v]
        ax.scatter(ix[:, 2], ix[:, 0], s=7, facecolors='none', edgecolors='white', linewidths=0.6)
        ax.set_title(f'{describe(row, seats)}\n{int(v.sum())} pont', pad=2)
        yt = np.linspace(0, R - 1, 4).round().astype(int)
        ax.set_yticks(yt)
        ax.set_yticklabels([f'{rng_m[i]:.1f}' for i in yt])
        xt = [0, AZ // 4, AZ // 2, 3 * AZ // 4, AZ - 1]
        ax.set_xticks(xt)
        ax.set_xticklabels([f'{az_deg[i]:.0f}' for i in xt])
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    for ax in axes[:, 0]:
        ax.set_ylabel('távolság (m)')
    for ax in axes[-1, :]:
        ax.set_xlabel('azimut (fok)')
    handles = [Line2D([], [], color=SEAT_COLORS.get(s, 'k'), lw=1.2, label=f'{s} zóna') for s in seats]
    handles.append(Line2D([], [], ls='none', marker='o', mfc='none', mec='k', ms=4, label='CFAR-pont'))
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), frameon=False, fontsize=6.5)
    if im is not None:
        cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
        cb.set_label('légzéssáv-teljesítmény (dB)')
    fig.savefig(a.out, dpi=300)
    plt.close(fig)
    print(f'[+] {a.out} ({a.width_cm:g} cm széles, 300 dpi) | ablakok: {files}')


if __name__ == '__main__':
    main()
