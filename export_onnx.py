"""
export_onnx.py - egy betanított ZoneROICPD checkpoint átalakítása hordozható ONNX modellé.

Az ONNX + onnxruntime pár a hordozható teszthez jó választás:
  - a mérési csapat gépére nem kell a teljes torch/CUDA, elég a `pip install onnxruntime numpy`
    (néhány száz MB, a torch telepítésének töredéke)
  - Windowson, Linuxon és macOS-en is fut, GPU nélkül is gyorsan
  - a modell forráskódja (cpd_model_zone.py) sem kell a célgépre: az .onnx fájl önmagában
    tartalmazza a számítási gráfot és a súlyokat (a zone_map.npz is bele van sütve, mert az a
    ROICrossAttention 'roi.m_full' bufferjeként a modell része, nem külön bemenet)
Használat:
  python export_onnx.py --model runs/cv_run/43/model_fold0.pth \\
      --zone-map "<npz_dir>/zone_map.npz" --out model_fold0.onnx

  # ha a checkpoint nem cross_attn/6.0-val tanult, add meg pontosan, mivel:
  python export_onnx.py --model ... --zone-map ... --roi-mode pool --out model_fold0.onnx
"""
import argparse
import numpy as np
import torch
import torch.nn as nn

from cpd_model_zone import build

# a kinyerő pipeline (aggregated_dataset_extractor.py) rögzített ablakméretei, statikus export-alakhoz.
# Ha nálad mások (pl. más RANGE_MIN_BIN/RANGE_MAX_BIN), igazítsd az értékeket.
T_WINDOW = 80
R_BINS = 24     # RANGE_MAX_BIN(28) - RANGE_MIN_BIN(4)
AZ_BINS = 16
EL_BINS = 8


class OnnxWrapper(nn.Module):
    """A ZoneROICPD dict-bemenetet 3 külön tenzorra bontja (az ONNX export ezt várja el), és a
    kimenetet már valószínűséggé alakítva (sigmoid) adja vissza, hogy a célgépen ne kelljen
    semmilyen torch-művelet a végső lépéshez."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, spatial, resp_power, resp_ratio):
        logits = self.model({'spatial': spatial, 'resp_power': resp_power, 'resp_ratio': resp_ratio})
        return torch.sigmoid(logits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='pl. model_fold0.pth')
    ap.add_argument('--zone-map', required=True, help='a tanitaskor hasznalt zone_map.npz')
    ap.add_argument('--roi-mode', default='cross_attn')
    ap.add_argument('--cross-attn-bias', type=float, default=6.0)
    ap.add_argument('--use-self-attention', action='store_true', default=True)
    ap.add_argument('--opset', type=int, default=18)
    ap.add_argument('--out', default='model.onnx')
    a = ap.parse_args()

    model = build(a.zone_map, roi_mode=a.roi_mode, cross_attn_bias=a.cross_attn_bias,
                  use_self_attention=a.use_self_attention)
    sd = torch.load(a.model, map_location='cpu')
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f'[!] load_state_dict: hianyzo={missing} varatlan={unexpected}')
        print('    (ha a roi.* kulcsok hianyoznak/nem varjak: a --roi-mode nem egyezik azzal, '
              'amivel ez a checkpoint tanult -- probald a masik erteket)')
    model.eval()
    wrapped = OnnxWrapper(model)
    wrapped.eval()

    # példa bemenet: csak az alakhoz kell az exporthoz, az értékek tetszőlegesek
    torch.manual_seed(0)
    ex_spatial = torch.randn(1, T_WINDOW, R_BINS, AZ_BINS)
    ex_power = torch.randn(1, R_BINS, EL_BINS, AZ_BINS)
    ex_ratio = torch.randn(1, R_BINS, EL_BINS, AZ_BINS)

    torch.onnx.export(
        wrapped, (ex_spatial, ex_power, ex_ratio), a.out,
        input_names=['spatial', 'resp_power', 'resp_ratio'], output_names=['zone_prob'],
        opset_version=a.opset, do_constant_folding=True,
        dynamic_axes=None,   # rögzített ablakméret, az élő pufferelő is mindig ugyanennyi frame-et ad
    )
    print(f'[+] {a.out}')

    # ---- validáció: a PyTorch és az ONNX Runtime kimenete egyezik-e ugyanazon a bemeneten
    with torch.no_grad():
        ref = wrapped(ex_spatial, ex_power, ex_ratio).numpy()
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(a.out, providers=['CPUExecutionProvider'])
        onnx_out = sess.run(None, {'spatial': ex_spatial.numpy(), 'resp_power': ex_power.numpy(),
                                   'resp_ratio': ex_ratio.numpy()})[0]
        diff = float(np.abs(ref - onnx_out).max())
        print(f'[validáció] max |PyTorch - ONNX| eltérés: {diff:.2e}  '
              f'{"OK" if diff < 1e-4 else "!! TÚL NAGY, ne küldd el így, jelezd vissza a kimenetet"}')
    except ImportError:
        print('[!] onnxruntime nincs telepítve a validációhoz (pip install onnxruntime) -- '
              'az export megtörtént, de nincs numerikus ellenőrzés')


if __name__ == '__main__':
    main()