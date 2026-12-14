"""
export_onnx_zonabemenet.py - ZoneROICPD checkpointok ONNX-exportja úgy, hogy a zónatérkép (zone_map.npz
'masks' tömbje) a modell bemenete legyen, ne beégetett állandó.

Miért: az eredeti export_onnx.py a tanításkori zónatérképet beleírja a gráfba, így más autóban
(más ülésgeometriánál) a zónák helyét csak újraexportálással lehetne átállítani. Ezzel az exporttal
a live csomag a futás elején betölti az aktuális autó zone_map.npz-jét, és minden ablaknál átadja a
modellnek; autónként nincs szükség exportra, csak kalibrációra (zona_kalibracio.py a live csomagban).

A számítás azonos a ZoneROICPD.forward-dal (kiértékelési módban); a különbség csak az, hogy a maszkból
származtatott mennyiségek (a kereszt-figyelem priorja, a maszkon belüli maximum és a légzés-
statisztikák súlyai) a bemenetből számolódnak. Az export után a szkript ellenőrzi:
  1. a tanításkori zónatérképpel az új ONNX ugyanazt adja, mint a PyTorch-modell;
  2. egy eltolt (más autót utánzó) zónatérképpel ugyanazt adja, mint az azzal a térképpel újraépített
     PyTorch-modell, vagyis a maszk valóban bemenetként hat.

Használat (a projektmappából):
  python export_onnx_zonabemenet.py --run-dir runs/cv_run/43 --zone-map "<npz_dir>/zone_map.npz" \\
      --out-dir cpd_live_export/models
  -> model_fold0..4.onnx és a hozzájuk tartozó norm_stats_fold0..4.json (a checkpoint saját statisztikája)
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch
import torch.nn as nn

from cpd_model_zone import build

T_WINDOW, R_BINS, EL_BINS, AZ_BINS, N_ZONES = 80, 24, 8, 16, 5


class ZoneMaskInputWrapper(nn.Module):
    """A betanított ZoneROICPD (roi_mode='cross_attn') kiértékelő forward-ja, a zónamaszkkal bemenetként.
    zone_masks: (5, R, EL, AZ) float32, a zone_map.npz 'masks' tömbje (lágy súlyok 0..1)."""

    def __init__(self, model):
        super().__init__()
        assert model.roi_mode == 'cross_attn', 'csak a cross_attn ROI-módú modell támogatott'
        self.m = model

    def forward(self, spatial, resp_power, resp_ratio, zone_masks):
        m = self.m
        B, T, R, A = spatial.shape
        Z = zone_masks.shape[0]
        f = m.spatial_encoder(spatial.reshape(B * T, 1, R, A))             # (B*T, C, R', AZ')
        BT, C, Rp, Ap = f.shape

        # --- kereszt-figyelem a bemeneti maszkkal (ROICrossAttention.forward, eval mód) ---
        m_az = zone_masks.amax(dim=2)                                      # (Z, R, AZ)
        mp = m_az.reshape(Z, Rp, R // Rp, Ap, A // Ap).mean(dim=(2, 4))    # = adaptive_avg_pool2d
        bias = torch.log(mp.clamp_min(1e-4)).reshape(Z, Rp * Ap) * m.roi.bias_scale
        flat = f.reshape(BT, C, Rp * Ap).permute(0, 2, 1)
        k_ = m.roi.k_proj(flat)
        v_ = m.roi.v_proj(flat)
        logits = torch.einsum('zc,bnc->bzn', m.roi.q, k_) / (C ** 0.5) + bias[None]
        attn = torch.softmax(logits, dim=-1)
        avg = torch.einsum('bzn,bnc->bzc', attn, v_)
        hard = (mp > 0).float()
        mx = (f.unsqueeze(1) * hard[None, :, None] - 1e4 * (1 - hard[None, :, None])).amax(dim=(-2, -1))
        z = torch.cat([avg, mx], dim=-1)                                   # (B*T, Z, 2C)

        z = m.proj(z).reshape(B, T, Z, -1).permute(0, 2, 1, 3)
        H = z.shape[-1]
        out, _ = m.temporal(z.reshape(B * Z, T, H))
        ctx = out.mean(dim=1).reshape(B, Z, -1)

        # --- légzésstatisztikák a bemeneti maszkkal (ZoneStats.forward) ---
        w = zone_masks / (zone_masks.sum(dim=(1, 2, 3), keepdim=True) + 1e-6)
        hard3 = (zone_masks > 0).float()

        def stats(x):
            av = torch.einsum('brea,zrea->bz', x, w)
            masked = x.unsqueeze(1) * hard3[None] - 1e4 * (1 - hard3[None])
            fl = masked.flatten(2)
            mxv, idx = fl.max(dim=2)
            Rr, E, Aa = x.shape[1:]
            r_pos = (idx // (E * Aa)).float() / Rr
            a_pos = (idx % Aa).float() / Aa
            return torch.stack([av, mxv, r_pos, a_pos], dim=-1)

        st = m.stat_proj(torch.cat([stats(resp_power), stats(resp_ratio)], dim=-1))
        token = torch.cat([ctx, st], dim=-1)
        if m.zone_attn is not None:
            token = m.zone_attn(token)
        assert m.zone_emb is None
        return torch.sigmoid(m.head(token).squeeze(-1))


def load_model(ckpt, zone_map, cfg):
    mk = dict(cfg.get('model_kwargs') or {})
    model = build(zone_map, **mk)
    sd = torch.load(ckpt, map_location='cpu')
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # a maszkból származó bufferek (roi.m_full, resp_stats.m/w) a checkpointban is benne vannak;
    # más zónatérképnél ezeket az új térképből kell venni, ezért azokat felülírjuk
    if missing or unexpected:
        raise SystemExit(f'checkpoint-eltérés: hiányzó={missing} váratlan={unexpected}')
    model.eval()
    return model


def model_with_masks(ckpt, zone_map_path, cfg):
    """A checkpoint súlyai, de a maszk-bufferek a megadott zónatérképből (összehasonlító referencia)."""
    model = load_model(ckpt, zone_map_path, cfg)
    ref = build(zone_map_path, **dict(cfg.get('model_kwargs') or {}))
    with torch.no_grad():
        model.roi.m_full.copy_(ref.roi.m_full)
        model.resp_stats.m.copy_(ref.resp_stats.m)
        model.resp_stats.w.copy_(ref.resp_stats.w)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True, help='pl. runs/cv_run/43 (model_foldK.pth + norm_stats_foldK.json)')
    ap.add_argument('--zone-map', required=True, help='a tanításkori zone_map.npz')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--opset', type=int, default=18)
    a = ap.parse_args()

    summ = os.path.join(a.run_dir, 'summary.json')
    cfg = json.load(open(summ)).get('cfg', {}) if os.path.exists(summ) else {}
    if not cfg.get('model_kwargs'):
        cfg['model_kwargs'] = {'roi_mode': 'cross_attn', 'cross_attn_bias': 6.0, 'use_self_attention': True}
    os.makedirs(a.out_dir, exist_ok=True)
    import onnxruntime as ort

    # eltolt zónatérkép a 2. ellenőrzéshez: 2 range-binnel hátrébb és 1 azimut-binnel jobbra
    zm = np.load(a.zone_map)
    alt_masks = np.roll(np.roll(zm['masks'], 2, axis=1), 1, axis=3).astype(np.float32)
    alt_path = os.path.join(a.out_dir, '_ellenorzo_eltolt_zone_map.npz')
    np.savez(alt_path, masks=alt_masks, seats=zm['seats'])

    g = torch.Generator().manual_seed(0)
    ex = (torch.randn(1, T_WINDOW, R_BINS, AZ_BINS, generator=g), torch.randn(1, R_BINS, EL_BINS, AZ_BINS, generator=g),
          torch.randn(1, R_BINS, EL_BINS, AZ_BINS, generator=g))
    masks_t = torch.as_tensor(zm['masks'].astype(np.float32))
    alt_t = torch.as_tensor(alt_masks)
    report = []
    for k in [int(x) for x in a.folds.split(',')]:
        ckpt = os.path.join(a.run_dir, f'model_fold{k}.pth')
        model = load_model(ckpt, a.zone_map, cfg)
        wrapped = ZoneMaskInputWrapper(model).eval()
        out = os.path.join(a.out_dir, f'model_fold{k}.onnx')
        torch.onnx.export(wrapped, ex + (masks_t,), out, input_names=['spatial', 'resp_power', 'resp_ratio', 'zone_masks'],
                          output_names=['zone_prob'], opset_version=a.opset, do_constant_folding=True, dynamo=False)
        shutil.copy(os.path.join(a.run_dir, f'norm_stats_fold{k}.json'), os.path.join(a.out_dir, f'norm_stats_fold{k}.json'))
        sess = ort.InferenceSession(out, providers=['CPUExecutionProvider'])
        feed = lambda mk: {'spatial': ex[0].numpy(), 'resp_power': ex[1].numpy(), 'resp_ratio': ex[2].numpy(), 'zone_masks': mk}
        with torch.no_grad():
            ref1 = torch.sigmoid(model({'spatial': ex[0], 'resp_power': ex[1], 'resp_ratio': ex[2]})).numpy()
            ref2 = torch.sigmoid(model_with_masks(ckpt, alt_path, cfg)(
                {'spatial': ex[0], 'resp_power': ex[1], 'resp_ratio': ex[2]})).numpy()
        d1 = float(np.abs(sess.run(None, feed(masks_t.numpy()))[0] - ref1).max())
        d2 = float(np.abs(sess.run(None, feed(alt_masks))[0] - ref2).max())
        dd = float(np.abs(ref1 - ref2).max())
        ok = d1 < 1e-4 and d2 < 1e-4
        report.append({'fold': k, 'tanitaskori_terkep_elteres': d1, 'eltolt_terkep_elteres': d2,
                       'a_ket_terkep_kimenete_kozti_kulonbseg': dd, 'ok': ok})
        print(f'[fold {k}] {out}: tanításkori térkép |Δ|={d1:.1e}, eltolt térkép |Δ|={d2:.1e} '
              f'(a két térkép kimenete {dd:.3f}-mal tér el) -> {"OK" if ok else "HIBA"}')
        if not ok:
            raise SystemExit('az ONNX nem egyezik a PyTorch-modellel')
    os.remove(alt_path)
    meta = {'forras_futas': os.path.abspath(a.run_dir), 'tanitaskori_zone_map': os.path.abspath(a.zone_map),
            'bemenetek': {'spatial': [1, T_WINDOW, R_BINS, AZ_BINS], 'resp_power': [1, R_BINS, EL_BINS, AZ_BINS],
                          'resp_ratio': [1, R_BINS, EL_BINS, AZ_BINS], 'zone_masks': [N_ZONES, R_BINS, EL_BINS, AZ_BINS]},
            'kimenet': 'zone_prob (1, 5), sorrend: D, FP, RL, RC, RR', 'ellenorzes': report}
    json.dump(meta, open(os.path.join(a.out_dir, 'export_info.json'), 'w'), ensure_ascii=False, indent=2)
    print(f'[+] kész: {a.out_dir}')


if __name__ == '__main__':
    main()
