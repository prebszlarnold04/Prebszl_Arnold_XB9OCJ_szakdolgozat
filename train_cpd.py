"""
train_cpd.py – CPD tanítás és kiértékelés (Zala mérések)

  python train_cpd.py --baseline      # fizikai baseline torch nélkül: mennyire választja el a
                                      # kinyert feature-készlet az élő és nem élő jeleneteket
  python train_cpd.py                 # csoportos keresztvalidáció a DL modellel, out-of-fold kiértékelés

A tanítás menete:
  * a címkék a labels_windows.csv-ből jönnek, öt zónára (D, FP, RL, RC, RR);
  * a foldok felvételcsoportok szerint készülnek (Group), így egy jelenet változatai nem kerülhetnek
    egyszerre a tanító- és a tesztoldalra;
  * minden ablak pontosan egyszer van tesztben (out-of-fold);
  * a normalizálási statisztika csak a train foldból számolódik, a korai leállítás egy belső
    validációs csoporton dönt;
  * a zónák kiegyensúlyozott súlyt kapnak a loss-ban (WeightedRandomSampler nélkül);
  * a metrikák zónánként, és külön a kemény negatívokon (dummy, gyerekülés, üres autó) is elkészülnek.
"""
import os
import copy
import json
import argparse
import numpy as np
import pandas as pd

from label_parser_zala import SEATS, LIVE_COLS, load_window_labels, zone_targets, zone_objects
from datahandler import (make_folds, inner_val_split, compute_norm_stats, save_stats, describe_fold,
                      load_npz, CPDWindowDataset)

CFG = dict(
    npz_dir='/media/prebszla/storage/users/arnold/Zala measurements/Processed_aggregated_dataset',
    csv=None,                                  # alapból <npz_dir>/labels_windows.csv
    out_dir='./runs/cv_run',                   # ehhez fűzi hozzá a main() a futás seedjét
    n_splits=5,
    fold_seed=42,  # ez dönti el, melyik felvétel melyik foldba kerül
                          
    seed=42,  # a modell tanítási seedje, egyben a belső validációs split és az augmentáció seedje
    epochs=30,
    patience=6,
    lr=3e-4,
    weight_decay=1e-2,    
    batch_size=16,
    num_workers=4,
    max_bad_frames=4,
    drop_uncertain=True,
    model='zone',                              # 'zone' = ZoneROICPD, 'legacy' = CoreDualBranchCPD
    zone_map=None,                             # alapból zone_map.npz
    input_keys=None,                           # modelltől függ, lásd INPUT_KEYS
    augment=True,
    aug=dict(time_reverse=0.5, gain_jitter_db=2.5, range_shift=1, az_shift=0,
             noise_std=0.10, crop_frames=None),
    zone_balance=True,
    untrained_zone_weight=0.0,   # 0 = a pozitív példa nélküli zónát nem tanítjuk csupa negatívra
    # Kemény negatívok. A hibaelemzés szerint a szivárgás szimmetrikus: D<->FP az FP téves
    # pozitívjainak 95%-ánál (alapszint 12%, kb. 8x), RC<->{RL,RR} a negatívok ~90%-ánál (alapszint
    # 50%, kb. 1.8x). A másik ismert nehéz negatív, ha tárgy (dummy/object/child_seat) van a
    # zónában. Mindkettőt felsúlyozzuk a lossban.
    hard_neg_neighbor_weight=3.0,   # negatív zóna, de a szomszédban ül valaki
    hard_neg_object_weight=2.0,     # negatív zóna, de dummy/object/child_seat van ott
    threshold=0.5,
    tune_threshold=False,   # bekapcsolva foldonként a fold saját validációján hangolja a zónánkénti
                            # küszöböt (a teszt-ablakokon soha). A validációs predikciók ettől
                            # függetlenül mindig mentődnek (val_predictions_fold{k}.csv).

    use_wandb=True,
    wandb_entity='norbertmarko-sze-research',
    wandb_project='bosch-cpd-pa',
    wandb_run='cross-attn_bias-6.0_seed43_other_metrics'
)
# Fizikai szomszédság: a kabin ülésrendjéből jön, nem tanult. Névalapú, ezért nem függ a SEATS
# sorrendjétől.

NEIGHBORS = {'D': ['FP'], 'FP': ['D'], 'RL': ['RC'], 'RC': ['RL', 'RR'], 'RR': ['RC']}

# --- 1. metrikák (numpy) ---
def _safe_div(a, b):
    return float(a) / float(b) if b else float('nan')


def zone_report(df, probs, thr=0.5, trainable=None):
    from sklearn.metrics import roc_auc_score
    y = zone_targets(df).astype(bool)
    obj = zone_objects(df)
    empty_car = (df['Scene_Class'] == 'Empty').to_numpy()
    pred = probs >= thr
    rows = []
    for i, s in enumerate(SEATS):
        yt, yp, p = y[:, i], pred[:, i], probs[:, i]
        tp, fn = int((yt & yp).sum()), int((yt & ~yp).sum())
        fp, tn = int((~yt & yp).sum()), int((~yt & ~yp).sum())
        rec, spec = _safe_div(tp, tp + fn), _safe_div(tn, tn + fp)
        prec = _safe_div(tp, tp + fp) if (tp + fp) else 0.0
        rows.append({
            'zone': s,
            'trainable': '' if trainable is None else ('igen' if trainable.get(s, True) else 'NINCS TANÍTÓADAT'),
            'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
            'accuracy': _safe_div(tp + tn, tp + tn + fp + fn),
            'pos_windows': int(yt.sum()),
            'pos_recordings': int(df[yt]['Recording'].nunique()),
            'recall': rec, 'precision': prec,
            'f1': 0.0 if (tp == 0) else _safe_div(2 * prec * rec, prec + rec),
            'specificity': spec,
            'balanced_acc': np.nanmean([rec, spec]),
            'auroc': roc_auc_score(yt, p) if 0 < yt.sum() < len(yt) else float('nan'),
            'fp_rate_object': float(yp[obj[:, i]].mean()) if obj[:, i].any() else float('nan'),
            'fp_rate_empty_car': float(yp[empty_car].mean()) if empty_car.any() else float('nan'),
        })
    table = pd.DataFrame(rows)
    if trainable is not None:
        ok = table['trainable'] == 'igen'
    else:
        ok = table['pos_windows'] > 0
    loc = localization_accuracy(df, probs)

    # mikro átlag: az összes (ablak, zóna) döntés egyben
    def agg(sub):
        tp, fp = int(sub['TP'].sum()), int(sub['FP'].sum())
        fn, tn = int(sub['FN'].sum()), int(sub['TN'].sum())
        r, p_ = _safe_div(tp, tp + fn), (_safe_div(tp, tp + fp) if tp + fp else 0.0)
        return {'accuracy': _safe_div(tp + tn, tp + tn + fp + fn), 'recall': r, 'precision': p_,
                'f1': (2 * p_ * r / (p_ + r) if p_ + r else 0.0),
                'specificity': _safe_div(tn, tn + fp),
                'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn}

    mi, mi_t = agg(table), agg(table[ok])
    macro = {m: float(table[m].mean()) for m in ['recall', 'precision', 'f1', 'accuracy']}
    macro_t = {m: float(table.loc[ok, m].mean()) for m in ['recall', 'precision', 'f1', 'accuracy']}
    # alapszint: a "minden ülés üres" modell pontossága
    trivial_acc = float(1.0 - y.mean())

    # jelenet-szint: van-e bárhol élő utas
    y_any, p_any = y.any(1), probs.max(1)
    scene = {
        **{f'micro_{k2}': v for k2, v in mi.items()},
        **{f'macro_{k2}': v for k2, v in macro.items()},
        'micro_balanced_acc': (mi['recall'] + mi['specificity']) / 2,
        'trivial_all_empty_acc': trivial_acc,
        'scene_auroc_living_vs_not': roc_auc_score(y_any, p_any) if 0 < y_any.sum() < len(y_any) else float('nan'),
        'scene_acc': float(((p_any >= thr) == y_any).mean()),
        **loc,
        'fp_rate_object_max': float(np.nanmax(table['fp_rate_object'])) if len(table) else float('nan'),
        'macro_auroc_all': float(table['auroc'].mean()),
    }
    return table, scene


def localization_accuracy(df, probs):
    """
    Egyszemélyes élő ablakokon: a legmagasabb valószínűségű zóna a valódi ülés-e?
    Ez a metrika akkor is értelmes, ha egy zónára nincs tanítóadat, mert csak a zónák sorrendjét
    nézi, nem az abszolút kalibrációt. Véletlen szint: 1/5 = 0.20.
    """
    y = zone_targets(df)
    single = y.sum(1) == 1
    if single.sum() == 0:
        return {'localization_acc': float('nan'), 'localization_n': 0}
    true_z = y[single].argmax(1)
    pred_z = probs[single].argmax(1)
    counts = np.bincount(true_z, minlength=y.shape[1])
    per_zone = [float((pred_z[true_z == z] == z).mean()) if counts[z] else float('nan')
                for z in range(y.shape[1])]
    return {
        'localization_acc': float((pred_z == true_z).mean()),
        # alapszint: mindig a leggyakoribb ülést tippeli
        'localization_majority_baseline': float(counts.max() / counts.sum()),
        # zónánkénti átlag, így nem elég, ha a modell csak a gyakori ülést találja el
        'localization_balanced': float(np.nanmean(per_zone)),
        'localization_n': int(single.sum()),
    }


def recording_report(df, probs):
    # azzal csoportosítunk, ami az oszlopok közül megvan, így a séma bármelyik verziójával fut
    key_col = next((c for c in ('Occupancy_Str', 'Scenario_ID') if c in df.columns), None)
    cols = ['Recording', 'Scene_Class'] + ([key_col] if key_col else [])
    out = df[cols].copy()
    for i, s in enumerate(SEATS):
        out[f'p_{s}'] = probs[:, i]
    agg = out.groupby(cols).mean().reset_index()
    return agg.round(3)



# --- 2. fizikai baseline (torch nélkül): a kinyerés sikerességének próbája ---
def physics_features(path):
    d = load_npz(path, ['spatial', 'liveness', 'resp_power', 'resp_ratio', 'spatial_static'])
    rp, rr = d['resp_power'], d['resp_ratio']
    dyn_map = d['spatial'].mean(0)                  # (R, AZ)
    lv = d['liveness']                              # (T, R)
    lv_mean = lv.mean(0)
    top = np.argsort(rp.ravel())[-20:]
    return {
        'resp_pow_contrast': np.percentile(rp, 99) - np.median(rp),
        'resp_ratio_at_top': rr.ravel()[top].mean(),
        'dyn_contrast': np.percentile(dyn_map, 99) - np.median(dyn_map),
        'live_contrast': lv_mean.max() - np.median(lv_mean),
        'live_temporal_std': lv[:, lv_mean.argmax()].std(),
        'static_level': np.median(d['spatial_static']),
    }


def run_baseline(df, npz_dir, folds, out_dir):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score

    use = np.where(df['Use'])[0]
    feats = pd.DataFrame([physics_features(os.path.join(npz_dir, df.at[i, 'Filename'])) for i in use], index=use)
    y = zone_targets(df).max(1)                     # élő utas bárhol
    oof = pd.Series(np.nan, index=df.index)
    for tr, te in folds:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight='balanced', max_iter=1000))
        clf.fit(feats.loc[tr], y[tr])
        oof[te] = clf.predict_proba(feats.loc[te])[:, 1]
    sub = df.loc[use].assign(p_living=oof[use], **feats)
    print('\n[baseline] jelenet-szintű élő/nem élő elválasztás, out-of-fold (csoportos CV):')
    for name, neg in [('élő vs minden más', ['Empty', 'Object']), ('élő vs üres autó', ['Empty']),
                      ('élő vs tárgy (dummy/gyerekülés)', ['Object'])]:
        m = sub['Scene_Class'].isin(['Living'] + neg)
        yy = (sub.loc[m, 'Scene_Class'] == 'Living').to_numpy()
        print(f'   {name:34s} AUROC = {roc_auc_score(yy, sub.loc[m, "p_living"]):.3f}')
    print('\n[baseline] egyedi feature-ök AUROC-ja (élő vs minden más, előjel nélkül):')
    for c in feats.columns:
        a = roc_auc_score(y[use], feats[c])
        print(f'   {c:20s} {max(a, 1 - a):.3f}')
    per_rec = sub.groupby(['Recording', 'Scene_Class'])['p_living'].mean().reset_index().sort_values('p_living')
    print('\n[baseline] felvételenkénti átlagos p(élő):')
    print(per_rec.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    os.makedirs(out_dir, exist_ok=True)
    # a seed az out_dir utolsó tagja (a main() így állítja össze)
    seed_tag = os.path.basename(out_dir)
    sub.to_csv(os.path.join(out_dir, f'baseline_oof_seed{seed_tag}.csv'), index=False)


# --- 3. DL tanítás (torch) ---
INPUT_KEYS = {'zone': ['spatial', 'resp_power', 'resp_ratio'], 'legacy': ['spatial', 'liveness']}


def build_model(cfg, n_zones=5):
    if cfg['model'] == 'legacy':
        from cpd_model import CoreDualBranchCPD
        return CoreDualBranchCPD(n_zones=n_zones)
    import cpd_model_zone
    return cpd_model_zone.build(cfg['zone_map'], n_zones=n_zones)


def run_cv(df, folds, cfg):
    import torch
    from torch.utils.data import DataLoader

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    wb = None
    if cfg['use_wandb']:
        try:
            import wandb
            wb = wandb.init(entity=cfg['wandb_entity'], project=cfg['wandb_project'], config=cfg,
                            name=cfg['wandb_run'] or os.path.basename(cfg['out_dir']),
                            job_type='grouped-cv', reinit=True)
            # step_metric nincs: az epoch foldonként újraindul, a wandb pedig nem rajzol görbét nem
            # monoton lépésnél. Marad a beépített Step, az 'epoch' és a 'fold' sima naplózott érték
            # (x-tengelynek ezek is választhatók). A wandb-be csak a loss-görbék (epochonként) és
            # a 4 makró metrika kerül (a futás végén, egyszer), lásd a run_cv végét.
            for m in ['val/loss', 'train/loss']:
                wandb.define_metric(m, summary='min')
            for m in ['oof/macro_accuracy', 'oof/macro_precision', 'oof/macro_recall', 'oof/macro_f1']:
                wandb.define_metric(m, summary='last')
        except Exception as e:
            print(f'[!] wandb indítás sikertelen ({e}) -> naplózás nélkül folytatom')
            wb = None

    def logits_of(model, inputs):
        out = model(inputs)
        if isinstance(out, (list, tuple)):
            out = torch.cat([o.reshape(o.shape[0], -1) for o in out], dim=1)
        return out                                               # (B, 5)

    def run_epoch(model, loader, loss_fn, opt=None, sel_loss=None):
        train = opt is not None
        model.train(train)
        tot, n, probs, idxs = 0.0, 0, [], []
        with torch.set_grad_enabled(train):
            for inputs, targets, idx in loader:
                inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
                y = targets['present'].to(device)
                logits = logits_of(model, inputs)
                if sel_loss is not None:           # csak a kiválasztott zónák számítanak
                    fn, m_ = sel_loss
                    loss = (fn(logits, y) * m_).sum() / (m_.sum() * len(y))
                else:
                    loss = loss_fn(logits, y, idx) if train else loss_fn(logits, y)
                if train:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                tot += loss.item() * len(y)
                n += len(y)
                probs.append(torch.sigmoid(logits).detach().cpu().numpy())
                idxs.append(idx.numpy())
        return tot / max(n, 1), np.concatenate(probs), np.concatenate(idxs)

    oof = np.full((len(df), len(SEATS)), np.nan, np.float32)
    oof_trainable = np.zeros((len(df), len(SEATS)), bool)
    os.makedirs(cfg['out_dir'], exist_ok=True)
    for k, (tr_all, te) in enumerate(folds):
        tr, va = inner_val_split(df, tr_all, frac=0.2, seed=cfg['seed'] + k)
        print(f"\n===== FOLD {k + 1}/{len(folds)} =====")
        for idx, name in [(tr, 'train'), (va, 'val'), (te, 'test')]:
            print('  ' + describe_fold(df, idx, name))

        stats = compute_norm_stats(df.iloc[tr]['Filename'], cfg['npz_dir'], cfg['input_keys'])
        save_stats(stats, os.path.join(cfg['out_dir'], f'norm_stats_fold{k}.json'))
        mk = lambda idx, aug, sh: DataLoader(
            CPDWindowDataset(df, idx, cfg['npz_dir'], stats, cfg['input_keys'], augment=aug,
                             aug_cfg=cfg['aug'], seed=cfg['seed'] + k),
            batch_size=cfg['batch_size'], shuffle=sh, num_workers=cfg['num_workers'], pin_memory=True)
        dl_tr, dl_va, dl_te = mk(tr, cfg['augment'], True), mk(va, False, False), mk(te, False, False)

        y_tr, y_va = zone_targets(df.iloc[tr]), zone_targets(df.iloc[va])
        pos = y_tr.sum(0)
        trainable = {s: bool(pos[i] > 0) for i, s in enumerate(SEATS)}

        # Zónánként kiegyensúlyozott súlyozás. A sima pos_weight csak a pozitív/negatív arányt
        # igazítja zónánként, a zónák egymáshoz viszonyított súlya a gyakoriságuk maradna: az RR
        # 258 pozitív ablakkal uralná a gradienst, a D és az FP 28-cal alig számítana. Itt minden
        # zóna azonos összsúlyt kap, zónán belül pedig a pozitívok és a negatívok is. Így a ritka
        # ülések ugyanannyit nyomnak, mint az RR, és mivel a fej közös a zónák között, ez át is adódik.
        W = np.zeros_like(y_tr)
        for i in range(len(SEATS)):
            p_, n_ = y_tr[:, i].sum(), (1 - y_tr[:, i]).sum()
            if p_ > 0:
                W[y_tr[:, i] == 1, i] = 0.5 / p_
            if n_ > 0:
                W[y_tr[:, i] == 0, i] = 0.5 / n_
        if not cfg['zone_balance']:
            # régi viselkedés: a zóna súlya a gyakoriságával arányos (csak összehasonlításhoz)
            W = W * (y_tr.shape[0] * np.ones_like(pos))[None, :] * (pos / max(pos.sum(), 1))[None, :]
        act = np.array([1.0 if pos[i] > 0 else cfg['untrained_zone_weight'] for i in range(len(SEATS))])
        W = W * act[None, :]
        # Kemény negatívok felsúlyozása: azokra a negatív ablakokra, ahol a szomszéd zónában ül
        # valaki vagy tárgy van a zónában, nagyobb a loss, ha a modell téved. Ez közvetlenül a
        # kimutatott szivárgásra hat. A zónakiegyensúlyozás után jön, hogy a kettő ne zavarja
        # egymást (az átlagos súly lent úgyis 1-re normálódik).
        obj_tr = zone_objects(df.iloc[tr])                              # (N,5) bool
        hard_neg_counts = {}
        for i, s in enumerate(SEATS):
            neg = y_tr[:, i] == 0
            nb_idx = [SEATS.index(n) for n in NEIGHBORS.get(s, []) if n in SEATS]
            nb_occupied = y_tr[:, nb_idx].sum(1) > 0 if nb_idx else np.zeros(len(y_tr), bool)
            is_object = obj_tr[:, i]
            mult = np.ones(len(y_tr))
            mult[neg & nb_occupied] *= cfg['hard_neg_neighbor_weight']
            mult[neg & is_object] *= cfg['hard_neg_object_weight']
            col_sum_before = W[:, i].sum()
            W[:, i] *= mult
            col_sum_after = W[:, i].sum()
            if col_sum_after > 0:
                # Minden zóna oszlopát visszaskálázzuk a kemény-negatív szorzás előtti összegre.
                # Enélkül a több szomszédú zónák (pl. RC: 2 szomszéd) a közös globális átlagon
                # keresztül elvennék a hangsúlyt a kevesebb szomszédúaktól (pl. RR: 1). Egy korábbi
                # futásban pont ez történt: a kemény-negatív súlyozás után az RR romlott (recall
                # 0.884->0.818, tárgy-FP 0.016->0.116), pedig semmi köze nem volt az RC szivárgásához.
                # A visszaskálázással a súlyozás csak az adott zónán belül (könnyű vs. nehéz negatív) számít.
                W[:, i] *= col_sum_before / col_sum_after
            hard_neg_counts[s] = int((neg & (nb_occupied | is_object)).sum())
        print(f"  kemény negatív ablak felsúlyozva (szomszéd foglalt VAGY tárgy ott): {hard_neg_counts}")
        W=W/W.mean()                       # átlagos súly 1 -> a tanulási ráta skálája marad
        print(f"  zóna-súlyok (összeg zónánként): {dict(zip(SEATS, np.round(W.sum(0), 2)))}"
              f"{' | augmentáció: ' + str(cfg['aug']) if cfg['augment'] else ' | augmentáció: KI'}")
        w_lookup = torch.tensor(W, dtype=torch.float32, device=device)
        idx_lookup = {int(g): r for r, g in enumerate(tr)}
        val_pos = y_va.sum(0) > 0
        print(f"  pos_weight zónánként: {dict(zip(SEATS, np.round(pos, 1)))}")
        if not all(trainable.values()):
            print(f"  [!] a trainben NINCS pozitív: {[s for s in SEATS if not trainable[s]]} "
                  f"-> ezekre a zónákra a teszt nem a modellt méri")
        # A modellválasztás csak azokat a zónákat nézi, ahol a validációban van pozitív. Különben
        # (pl. a 3. foldon) a val loss úgy is nullához tart, hogy a modell a degenerált "ezen az
        # ülésen soha nincs senki" megoldást tanulja meg.
        sel_mask = torch.tensor(val_pos.astype(np.float32), device=device)
        if sel_mask.sum() == 0:
            sel_mask = torch.ones(len(SEATS), device=device)
        bce = torch.nn.BCEWithLogitsLoss(reduction='none')

        def loss_fn(logits, y, idx=None):
            if idx is None:                    # validáció/teszt: sima átlag
                return bce(logits, y).mean()
            rows = torch.tensor([idx_lookup[int(g)] for g in idx], device=device)
            return (bce(logits, y) * w_lookup[rows]).mean()

        sel_loss_fn = bce

        model = build_model(cfg, len(SEATS)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
        best, best_state, wait, hist = float('inf'), None, 0, []
        for ep in range(cfg['epochs']):
            l_tr, _, _ = run_epoch(model, dl_tr, loss_fn, opt)
            l_va, p_va, i_va = run_epoch(model, dl_va, loss_fn, sel_loss=(sel_loss_fn, sel_mask))
            sched.step(l_va)
            _, sc_va = zone_report(df.iloc[i_va], p_va, cfg['threshold'], trainable)
            lr_now = opt.param_groups[0]['lr']
            hist.append({'epoch': ep, 'train_loss': l_tr, 'val_loss_selected_zones': l_va,
                         'lr': lr_now, **sc_va})
            print(f"  ep {ep:02d} | train {l_tr:.4f} | val* {l_va:.4f} | val loc "
                  f"{sc_va['localization_balanced']:.2f} | val scene-AUROC "
                  f"{sc_va['scene_auroc_living_vs_not']:.3f} | lr {lr_now:.1e}")
            if wb:
                row = {
                    # tanulási görbék (minden fold egy közös panelen)
                    'train/loss': l_tr, 'val/loss': l_va, 'train/lr': lr_now,
                    # foldonként külön sorozat, hogy egymásra lehessen rajzolni őket
                    f'fold{k}/train_loss': l_tr, f'fold{k}/val_loss': l_va,
                    # x-tengelynek választható értékek
                    'epoch': ep, 'fold': k + 1,
                }
                # A val/* és a zónánkénti (TP/FP/FN/TN stb.) metrikákat nem naplózzuk: a wandb-ben
                # csak a loss-görbék és a futás végén egyszer a 4 makró metrika (oof/macro_*) jelenik
                # meg. A részletek a konzolon, a zone_report_seed*.csv-ben és a summary.json-ban vannak.
                wb.log(row)
            if l_va < best - 1e-4:
                best, best_state, wait = l_va, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= cfg['patience']:
                    print(f"  early stop (legjobb val loss {best:.4f})")
                    break
        model.load_state_dict(best_state)
        torch.save(best_state, os.path.join(cfg['out_dir'], f'model_fold{k}.pth'))
        _, p_va_best, i_va_best = run_epoch(model, dl_va, loss_fn)
        val_pred = df.iloc[i_va_best][['Filename', 'Recording', 'Scene_Class'] + LIVE_COLS].copy()
        for i, s in enumerate(SEATS):
            val_pred[f'p_{s}'] = p_va_best[:, i]
        val_pred.to_csv(os.path.join(cfg['out_dir'], f'val_predictions_fold{k}_seed{cfg["seed"]}.csv'), index=False)
         # Zónánkénti küszöb ezen a validációs halmazon, a teszten soha.
         # Egyelőre minden zónára ugyanaz a küszöb, mert a hangolt érték foldonként nagyon
         # ingadozik (0.5-0.9), a teszten pedig nem lehet hangolni.
        thr_vec = np.full(len(SEATS), cfg['threshold'])
        y_va_best = zone_targets(df.iloc[i_va_best])
        if cfg['tune_threshold']:
            for i, s in enumerate(SEATS):
                if y_va_best[:, i].sum() == 0:
                    continue
                best_f1, best_t = -1.0, cfg['threshold']
                for t in np.arange(0.05, 0.96, 0.01):
                    pr = p_va_best[:, i] >= t
                    tp = int((y_va_best[:, i].astype(bool) & pr).sum())
                    fp_ = int((~y_va_best[:, i].astype(bool) & pr).sum())
                    fn = int((y_va_best[:, i].astype(bool) & ~pr).sum())
                    f1 = 2 * tp / max(2 * tp + fp_ + fn, 1)
                    if f1 > best_f1:
                        best_f1, best_t = f1, t
                thr_vec[i] = best_t
            with open(os.path.join(cfg['out_dir'], f'thresholds_fold{k}.json'), 'w') as f:
                json.dump({s: round(float(thr_vec[i]), 2) for i, s in enumerate(SEATS)}, f, indent=1)
            print(f"  fold-sajat kuszobok (a fold VALIDACIOJAN hangolva, a teszten csak alkalmazva): "
                  f"{dict(zip(SEATS, np.round(thr_vec, 2)))}")

        _, p_te, i_te = run_epoch(model, dl_te, loss_fn)
        oof[i_te] = p_te
        for i, s in enumerate(SEATS):
            oof_trainable[i_te, i] = trainable[s]
        pd.DataFrame(hist).to_csv(os.path.join(cfg['out_dir'], f'history_fold{k}_seed{cfg["seed"]}.csv'), index=False)
        t, sc = zone_report(df.iloc[i_te], p_te, cfg['threshold'], trainable)
        # A foldonkénti TEST metrikákat sem naplózzuk wandb-be (ugyanaz az ok, mint az epoch-
        # ciklusban); az OOF összesítés a futás végén úgyis tartalmazza őket a teljes adatra.
        print(f"  TEST fold {k + 1}: scene-AUROC {sc['scene_auroc_living_vs_not']:.3f}, "
              f"lokalizáció {sc['localization_acc']:.3f} (n={sc['localization_n']}), "
              f"macro-F1 (tanított zónák) {sc['macro_f1']:.3f}")

    # ---- out-of-fold összesítés
    done = ~np.isnan(oof[:, 0])
    y_all = zone_targets(df)
    tr_frac = {}
    for i, s in enumerate(SEATS):
        pos = done & (y_all[:, i] > 0)          # csak az adott zóna pozitív ablakai számítanak
        tr_frac[s] = float(oof_trainable[pos, i].mean()) if pos.any() else 1.0
    trainable_oof = {s: tr_frac[s] > 0.5 for s in SEATS}
    print('\n[taníthatóság] a zóna pozitív ablakainak hány százalékánál volt tanítóadat a foldban:',
          {s: f'{100 * v:.0f}%' for s, v in tr_frac.items()})
    table, scene = zone_report(df[done], oof[done], cfg['threshold'], trainable_oof)
    print('\n===== OUT-OF-FOLD EREDMÉNY (minden használt ablak egyszer volt tesztben) =====')
    print(table.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in scene.items()}, indent=1))
    bad = [s for s in SEATS if not trainable_oof[s]]
    if bad:
        print(f"\n[!] FIGYELEM: {bad} zónáknál a tesztfold trainjében nem volt pozitív példa\n"
              f"    (1-1 felvétel / zóna). Ezeknek a soroknak a recall/AUROC értéke NEM a modell\n"
              f"    teljesítményét méri. Az érdemi számok: a 'igen' jelölésű zónák és a lokalizáció.")
    pred = df[done][['Filename', 'Recording', 'Scene_Class'] + LIVE_COLS].copy()
    for i, s in enumerate(SEATS):
        pred[f'p_{s}'] = oof[done, i]
    pred.to_csv(os.path.join(cfg['out_dir'], f'oof_predictions_seed{cfg["seed"]}.csv'), index=False)
    table.to_csv(os.path.join(cfg['out_dir'], f'zone_report_seed{cfg["seed"]}.csv'), index=False)
    recording_report(df[done], oof[done]).to_csv(
        os.path.join(cfg['out_dir'], f'recording_report_seed{cfg["seed"]}.csv'), index=False)
    with open(os.path.join(cfg['out_dir'], 'summary.json'), 'w') as f:
        json.dump({'cfg': cfg, 'scene': scene}, f, indent=1, default=str)
    if wb:
        import wandb
        # A wandb-be a 4 makró metrika, a zónánkénti oszlopdiagram (oof_bar), a zónánkénti PR-görbék
        # és az ülésenkénti lokalizációs konfúziós mátrix megy. A többi (micro_*, scene_*, trivial_*,
        # fp_rate_*, oof_zone/* TP/FP/FN/TN) a konzolon, a zone_report_seed*.csv-ben és a
        # summary.json-ban van.
        wb.log({
            'oof/macro_accuracy': scene['macro_accuracy'],
            'oof/macro_precision': scene['macro_precision'],
            'oof/macro_recall': scene['macro_recall'],
            'oof/macro_f1': scene['macro_f1'],
        })
        # oszlopdiagram: zónánkénti recall / precision / F1 egy panelen
        for m in ['recall', 'precision', 'f1']:
            wb.log({f'oof_bar/{m}': wandb.plot.bar(
                wandb.Table(data=[[r['zone'], float(r[m])] for _, r in table.iterrows()],
                            columns=['zone', m]), 'zone', m, title=f'Zónánkénti {m} (out-of-fold)')})
        y_oof = zone_targets(df[done])
        for i, s_ in enumerate(SEATS):
            if trainable_oof[s_]:
                wb.log({f'oof_curve/{s_}_pr': wandb.plot.pr_curve(
                    y_oof[:, i].astype(int), np.stack([1 - oof[done, i], oof[done, i]], 1),
                    labels=['empty', 'occupied'])})
        # ülésenkénti (lokalizációs) zavarmátrix: melyik ülést melyikkel téveszti össze
        single = y_oof.sum(1) == 1
        if single.any():
            wb.log({'oof/localization_confusion': wandb.plot.confusion_matrix(
                y_true=y_oof[single].argmax(1).tolist(),
                preds=oof[done][single].argmax(1).tolist(), class_names=SEATS)})
        wb.finish()


# --- main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', action='store_true')
    ap.add_argument('--npz-dir', default=CFG['npz_dir'])
    ap.add_argument('--out-dir', default=CFG['out_dir'])
    ap.add_argument('--epochs', type=int, default=CFG['epochs'])
    ap.add_argument('--model', choices=['zone', 'legacy'], default=CFG['model'])
    ap.add_argument('--zone-map', default=None) # alapból zone_map.npz
    ap.add_argument('--no-aug', action='store_true')
    ap.add_argument('--no-zone-balance', action='store_true',
                    help='visszatérés a régi, gyakoriság szerinti súlyozáshoz (összehasonlításhoz)')
    ap.add_argument('--hard-neg-neighbor-weight', type=float, default=None)
    ap.add_argument('--hard-neg-object-weight', type=float, default=None)
    ap.add_argument('--no-hard-neg', action='store_true', help='kemény-negatív felsúlyozás kikapcsolása')
    ap.add_argument('--roi-mode', choices=['pool', 'cross_attn'], default='cross_attn',
                    help="'cross_attn': tanulható, a kalibrált maszkkal bias-elt attention a kemény "
                         "ROI-pooling helyett (ld. cpd_model_zone.py ROICrossAttention docstringje)")
    ap.add_argument('--cross-attn-bias', type=float, default=6.0)
    ap.add_argument('--no-self-attention', action='store_true',
                    help='a zónák közötti self-attention kikapcsolása (összehasonlításhoz)')

    ap.add_argument('--no-wandb', action='store_true')
    ap.add_argument('--wandb-project', default=CFG['wandb_project'])
    ap.add_argument('--wandb-run', '--name', dest='wandb_run', default=None)
    ap.add_argument('--fold-seed', type=int, default=None, help='a foldok generálásához használt véletlen; ha nincs, a CFG-beli fold_seed-et használja')
    ap.add_argument('--seed', type=int, default=None,
                    help='a modell tanítási véletlenét vezérli; seedenkénti futtatás/ensemble-hez')
    ap.add_argument('--tune-threshold', action='store_true',
                    help='a fold validációján hangolja a zónánkénti küszöböt (különben a CFG-beli threshold-ot használja)')
    a = ap.parse_args()
    cfg = dict(CFG, npz_dir=a.npz_dir, out_dir=a.out_dir, epochs=a.epochs, model=a.model)
    # a parancssori érték csak akkor írja felül a CFG-t, ha meg is adtuk
    if a.seed is not None:
        cfg['seed'] = a.seed
    if a.fold_seed is not None:
        cfg['fold_seed'] = a.fold_seed
    # a kimeneti mappa mindig a használt seeddel egészül ki (pl. ./runs/cv_run/42), így több seed
    # futtatásakor nem írják felül egymást, akkor sem, ha csak a --seed-et adjuk meg
    cfg['out_dir'] = os.path.join(a.out_dir, str(cfg['seed']))
    if a.no_aug:
        cfg['augment'] = False
    if a.no_zone_balance:
        cfg['zone_balance'] = False
    if a.no_wandb:
        cfg['use_wandb'] = False
    if a.hard_neg_neighbor_weight is not None:
        cfg['hard_neg_neighbor_weight'] = a.hard_neg_neighbor_weight
        cfg['hard_neg_object_weight'] = a.hard_neg_object_weight
    if a.no_hard_neg:
        cfg['hard_neg_neighbor_weight'] = 1.0
        cfg['hard_neg_object_weight'] = 1.0
    if a.tune_threshold:
        cfg['tune_threshold'] = True
    cfg['model_kwargs'] = dict(roi_mode=a.roi_mode, cross_attn_bias=a.cross_attn_bias,
            use_self_attention=not a.no_self_attention)

    cfg.update(wandb_project=a.wandb_project, wandb_run=a.wandb_run or CFG['wandb_run'])
    cfg['zone_map'] = a.zone_map or os.path.join(cfg['npz_dir'], 'zone_map.npz')
    cfg['input_keys'] = cfg['input_keys'] or INPUT_KEYS[cfg['model']]
    if cfg['model'] == 'zone' and not os.path.exists(cfg['zone_map']):
        raise SystemExit(f"Hiányzik: {cfg['zone_map']} -> futtasd előbb a calibrate_zones.py-t")
    csv = cfg['csv'] or os.path.join(cfg['npz_dir'], 'labels_windows.csv')

    df = load_window_labels(csv, cfg['npz_dir'], cfg['max_bad_frames'], cfg['drop_uncertain'])
    folds = make_folds(df, cfg['n_splits'], cfg['fold_seed'])
    print('\n[folds] tesztcsoportok foldonként:')
    for k, (_, te) in enumerate(folds):
        print(f"   fold {k + 1}: {sorted(df.iloc[te]['Group'].unique())}")

    if a.baseline:
        run_baseline(df, cfg['npz_dir'], folds, cfg['out_dir'])
    else:
        run_cv(df, folds, cfg)


if __name__ == '__main__':
    main()