"""
cpd_model_zone_exp.py - a ZoneROICPD kísérleti (ablációs) változata.

A cpd_model_zone.py változatlan marad (a D ág és a telepített ONNX modell is azt használja).
Ez a fájl ugyanazokból az építőelemekből (SpatialEncoder, ROIPool, ROICrossAttention, ZoneStats,
ZoneSelfAttention) rak össze egy kapcsolókkal hangolható változatot az E3, E5 és I1-I4 ágakhoz.

Alapértelmezett kapcsolókkal (temporal='lstm', mindhárom bemenet) a modell modulnevei,
paraméterszáma, inicializálási sorrendje és így kimenete is azonos a ZoneROICPD-vel
(tests/test_arms.py ellenőrzi), vagyis az ablációk tényleg egyetlen változtatást jelentenek.

Kapcsolók:
  temporal      'lstm' (D) | 'transformer' (E3) | 'mean' (E5)
  pos_encoding  csak 'transformer' mellett: szinuszos pozíciókódolás (alapból be). Nélküle a
                transzformátor-kódoló a frame-ek sorrendjére érzéketlen halmazmodell lenne.
  input_keys    a felhasznált bemenetek részhalmaza: 'spatial', 'resp_power', 'resp_ratio'
                (I1: csak spatial, I2/I3: spatial + egy légzéstérkép, I4: csak ZoneStats)

E5 pontos változata (dokumentálva): a kereszt-figyelem (ROI) kimenetét a meglévő vetítés
(Linear 2C->H, LayerNorm, SiLU) frame-enként H=96 dimenzióra képezi, majd ezeket a zónánkénti
frame-vektorokat a T tengely mentén egyszerűen átlagoljuk. Ez pontosan a BiLSTM és az azt követő
időátlag helyére lép; a token dimenziója (96 + 48 = 144) és a modell többi része változatlan.
"""
import math
import torch
import torch.nn as nn

from cpd_model_zone import (masks_to_az, ROIPool, ROICrossAttention, SpatialEncoder, ZoneStats,
                            ZoneSelfAttention)

ALL_INPUTS = ('spatial', 'resp_power', 'resp_ratio')
RESP_KEYS = ('resp_power', 'resp_ratio')


def sinusoidal_pe(T, dim, device=None, dtype=torch.float32):
    pos = torch.arange(T, device=device, dtype=dtype)[:, None]
    i = torch.arange(0, dim, 2, device=device, dtype=dtype)
    div = torch.exp(-math.log(10000.0) * i / dim)
    pe = torch.zeros(T, dim, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe


class ZoneROICPDExp(nn.Module):
    def __init__(self, masks, n_zones=5, c_spatial=64, hidden=96, dropout=0.5, roi_jitter=1,
                 roi_mode='cross_attn', cross_attn_bias=6.0, use_self_attention=True,
                 self_attn_heads=4, temporal='lstm', pos_encoding=True, input_keys=ALL_INPUTS):
        super().__init__()
        input_keys = tuple(input_keys)
        bad = [k for k in input_keys if k not in ALL_INPUTS]
        if bad or not input_keys:
            raise ValueError(f'input_keys: a {ALL_INPUTS} nem üres részhalmaza kell, kaptam: {input_keys}')
        if temporal not in ('lstm', 'transformer', 'mean'):
            raise ValueError(f"temporal: 'lstm' | 'transformer' | 'mean', kaptam: {temporal!r}")
        self.n_zones = n_zones
        self.input_keys = input_keys
        self.use_spatial = 'spatial' in input_keys
        self.resp_keys = [k for k in RESP_KEYS if k in input_keys]
        self.temporal_mode = temporal
        self.pos_encoding = bool(pos_encoding) and temporal == 'transformer'
        self.roi_mode = roi_mode
        self.hidden = hidden

        # A modulok létrehozási sorrendje megegyezik a ZoneROICPD-ével (azonos init azonos seednél).
        if self.use_spatial:
            self.spatial_encoder = SpatialEncoder(c_spatial)
            masks_az = masks_to_az(masks)
            if roi_mode == 'cross_attn':
                self.roi = ROICrossAttention(masks_az, c_spatial, roi_jitter=roi_jitter,
                                             bias_scale=cross_attn_bias)
            elif roi_mode == 'pool':
                self.roi = ROIPool(masks_az, roi_jitter=roi_jitter)
            else:
                raise ValueError(f"roi_mode: 'pool' vagy 'cross_attn', kaptam: {roi_mode!r}")
        if self.resp_keys or self.use_spatial:
            # a ZoneROICPD itt hozza létre (pufferek, nincs paraméter) -> a sorrend nem számít,
            # de a state_dict kulcsai így egyeznek
            self.resp_stats = ZoneStats(masks)
        if self.use_spatial:
            self.proj = nn.Sequential(nn.Linear(2 * c_spatial, hidden), nn.LayerNorm(hidden), nn.SiLU())
            if temporal == 'transformer':
                layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=4, batch_first=True,
                                                   dim_feedforward=2 * hidden, dropout=dropout)
                self.temporal = nn.TransformerEncoder(layer, num_layers=1)
            elif temporal == 'lstm':
                self.temporal = nn.LSTM(hidden, hidden // 2, num_layers=1, batch_first=True,
                                        bidirectional=True)
            else:
                self.temporal = None                                   # E5: időátlag
        if self.resp_keys:
            self.stat_proj = nn.Sequential(nn.Linear(len(self.resp_keys) * self.resp_stats.n_feat, hidden // 2),
                                           nn.LayerNorm(hidden // 2), nn.SiLU())

        tok_dim = (hidden if self.use_spatial else 0) + (hidden // 2 if self.resp_keys else 0)
        self.tok_dim = tok_dim
        self.use_self_attention = use_self_attention
        self.zone_attn = ZoneSelfAttention(tok_dim, n_heads=self_attn_heads, dropout=dropout) \
            if use_self_attention else None
        self.head = nn.Sequential(
            nn.Linear(tok_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1))

    def _spatial_tokens(self, sp):
        B, T, R, A = sp.shape
        Z = self.n_zones
        f = self.spatial_encoder(sp.reshape(B * T, 1, R, A))
        z = self.roi(f)
        z = self.proj(z).reshape(B, T, Z, -1).permute(0, 2, 1, 3)       # (B, Z, T, H)
        H = z.shape[-1]
        seq = z.reshape(B * Z, T, H)
        if self.temporal_mode == 'lstm':
            out, _ = self.temporal(seq)
        elif self.temporal_mode == 'transformer':
            if self.pos_encoding:
                seq = seq + sinusoidal_pe(T, H, seq.device, seq.dtype)[None]
            out = self.temporal(seq)
        else:
            out = seq                                                   # E5: nincs időbeli modul
        return out.mean(dim=1).reshape(B, Z, -1)                        # (B, Z, H)

    def forward(self, inputs):
        parts = []
        if self.use_spatial:
            parts.append(self._spatial_tokens(inputs['spatial']))
        if self.resp_keys:
            st = torch.cat([self.resp_stats(inputs[k]) for k in self.resp_keys], dim=-1)
            parts.append(self.stat_proj(st))
        token = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        if self.zone_attn is not None:
            token = self.zone_attn(token)
        return self.head(token).squeeze(-1)                             # (B, Z)


def build(masks_path, n_zones=5, **kw):
    import numpy as np
    masks = np.load(masks_path)['masks']
    if masks.shape[0] != n_zones:
        raise ValueError(f'{masks_path}: {masks.shape[0]} zóna a várt {n_zones} helyett')
    return ZoneROICPDExp(masks, n_zones=n_zones, **kw)
