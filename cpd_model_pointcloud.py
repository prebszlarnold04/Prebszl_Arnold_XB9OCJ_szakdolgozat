"""
cpd_model_pointcloud.py - az F ág modellje: ritka pontfelhő, zónánkénti pooling.

Bemenet (az exp_data.PointCloudDataset kulcsai):
  pc_feat  (B, K, 5)  pontonkénti jellemzők, a tanító fold statisztikájával standardizálva:
                      távolság (m), azimut (fok), eleváció (fok), teljesítmény (dB), resp_ratio
  pc_valid (B, K)     1 = valódi pont, 0 = kitöltés
  pc_zone  (B, K)     a pont zónája (0..Z-1) a zone_map.npz maszkja szerint, -1 = egyik zónáé sem
Kimenet: (B, Z) logit, ugyanaz a séma, mint a D ágé.

Felépítés (F1):
  1. megosztott PointNet-lite pontkódoló: pontonként ugyanaz az MLP (5 -> 64 -> 128)
  2. zónánkénti pooling: a zónához rendelt pontok átlaga és maximuma, plusz log(1 + pontszám)
  3. vetítés a D tokenméretére (144), üres zónánál tanulható "nincs pont" beágyazás
  4. (F2) zónák közötti önfigyelem, ugyanaz a ZoneSelfAttention, mint a D-ben
  5. minden zónára közös fej (D-vel azonos), zónaazonosító beágyazás nincs
A pont zónához rendelése a legnagyobb maszksúlyú zóna szerint történik (kemény hozzárendelés),
a hozzárendelést az adatbetöltő végzi, így a range-eltolásos augmentáció után is helyes marad.
"""
import torch
import torch.nn as nn

from cpd_model_zone import ZoneSelfAttention

N_POINT_FEAT = 5


class PointNetZoneCPD(nn.Module):
    def __init__(self, n_zones=5, in_feat=N_POINT_FEAT, point_dims=(64, 128), hidden=96,
                 tok_dim=144, dropout=0.5, use_self_attention=False, self_attn_heads=4):
        super().__init__()
        self.n_zones = n_zones
        layers, d = [], in_feat
        for h in point_dims:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
            d = h
        self.point_mlp = nn.Sequential(*layers)                  # megosztott pontkódoló
        self.c_point = d
        self.pool_proj = nn.Sequential(nn.Linear(2 * d + 1, tok_dim), nn.LayerNorm(tok_dim), nn.SiLU())
        self.no_point = nn.Parameter(torch.zeros(tok_dim))       # üres zóna beágyazása
        nn.init.normal_(self.no_point, std=0.02)
        self.tok_dim = tok_dim
        self.use_self_attention = use_self_attention
        self.zone_attn = ZoneSelfAttention(tok_dim, n_heads=self_attn_heads, dropout=dropout) \
            if use_self_attention else None
        self.head = nn.Sequential(
            nn.Linear(tok_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, inputs):
        x = inputs['pc_feat']                                    # (B, K, F)
        valid = inputs['pc_valid'] > 0.5                         # (B, K)
        zone = inputs['pc_zone'].long()                          # (B, K)
        Z = self.n_zones
        h = self.point_mlp(x)                                    # (B, K, C)
        zid = torch.arange(Z, device=x.device)
        oh = (zone[:, :, None] == zid[None, None, :]) & valid[:, :, None]   # (B, K, Z)
        ohf = oh.float()
        cnt = ohf.sum(1)                                         # (B, Z)
        mean = torch.einsum('bkc,bkz->bzc', h, ohf) / cnt.clamp_min(1.0)[..., None]
        neg = torch.finfo(h.dtype).min / 4
        hm = h[:, :, None, :].masked_fill(~oh[..., None], neg)  # (B, K, Z, C)
        mx = hm.amax(dim=1)                                      # (B, Z, C)
        has = cnt > 0
        mx = torch.where(has[..., None], mx, torch.zeros_like(mx))
        tok = self.pool_proj(torch.cat([mean, mx, torch.log1p(cnt)[..., None]], dim=-1))
        tok = torch.where(has[..., None], tok, self.no_point.expand_as(tok))
        if self.zone_attn is not None:
            tok = self.zone_attn(tok)
        return self.head(tok).squeeze(-1)                        # (B, Z)


def build(n_zones=5, **kw):
    return PointNetZoneCPD(n_zones=n_zones, **kw)
