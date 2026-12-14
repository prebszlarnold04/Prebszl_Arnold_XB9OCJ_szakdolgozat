"""
cpd_model_hybrid.py - H1: sűrű (D) és ritka (F) reprezentáció modellen belüli fúziója.

Kérdés: hordoz-e a CFAR-pontfelhő olyan információt, amelyet a sűrű térképes D nem használ ki?
A H0 (hybrid_oof.py) ugyanezt tanítás nélkül, a kimenetek szintjén vizsgálja; a H1 ott mutathat
többet, ahol a két reprezentáció jellemzői együtt, a zónák közötti önfigyelem előtt hatnak.

Felépítés (minden építőelem a meglévő modulokból, változtatás nélkül):
  sűrű ág   : a ZoneROICPD (D) teljes zónatoken-útvonala: SpatialEncoder -> ROICrossAttention
              -> vetítés -> BiLSTM -> időátlag, plusz ZoneStats -> (B, Z, 144)
              (a D saját önfigyelése és feje itt nem fut: azokat a fúzió utáni közös rész adja)
  ritka ág  : a PointNetZoneCPD (F) zónatoken-útvonala: pontonkénti MLP -> zónánkénti átlag,
              maximum, log(1 + pontszám) -> vetítés, üres zónánál "nincs pont" beágyazás -> (B, Z, 144)
  fúzió     : zónánként összefűzés (288) -> Linear -> LayerNorm -> SiLU (144)
  közös rész: ZoneSelfAttention (mint a D-ben) -> közös fej (mint a D-ben), zónabeágyazás nincs
Kimenet: (B, Z) logit, ugyanaz a séma, mint a D és az F ágé.

Ritka-ág kiejtés (modality dropout, alapból 0): tanításkor ekkora valószínűséggel a ritka token
helyére a "nincs pont" beágyazás kerül, hogy a modell ne támaszkodjon kizárólag egyik ágra.
Alapból kikapcsolt, hogy a H1 a lehető legegyszerűbb fúzió legyen (a dolgozatban ez az előre
rögzített változat); a kapcsolót csak kiegészítő vizsgálathoz érdemes használni.

Számítási költség: a sűrű ág teljes egészében fut, tehát a H1 nem takarít meg számítást a D-hez
képest (FLOPs kb. a D-é + a pontkódolóé). A H1 csak a pontosságra vonatkozó kérdést vizsgálja.
"""
import numpy as np
import torch
import torch.nn as nn

from cpd_model_zone import ZoneROICPD, ZoneSelfAttention
from cpd_model_pointcloud import PointNetZoneCPD

DENSE_KEYS = ('spatial', 'resp_power', 'resp_ratio')
PC_KEYS = ('pc_feat', 'pc_valid', 'pc_zone')


class HybridZoneCPD(nn.Module):
    def __init__(self, masks, n_zones=5, roi_mode='cross_attn', cross_attn_bias=6.0, hidden=96,
                 c_spatial=64, dropout=0.5, use_self_attention=True, self_attn_heads=4,
                 sparse_dropout=0.0):
        super().__init__()
        self.n_zones = n_zones
        # sűrű ág: a D, önfigyelés nélkül; a fejét nem használjuk (Identity, hogy ne legyen
        # tanulatlan, gradiens nélküli paraméter a paraméterszámban)
        self.dense = ZoneROICPD(masks, n_zones=n_zones, c_spatial=c_spatial, hidden=hidden,
                                dropout=dropout, roi_mode=roi_mode, cross_attn_bias=cross_attn_bias,
                                use_self_attention=False)
        self.dense.head = nn.Identity()
        tok_dim = hidden + hidden // 2                            # 144, mint a D-ben
        # ritka ág: az F, önfigyelés és fej nélkül
        self.sparse = PointNetZoneCPD(n_zones=n_zones, hidden=hidden, tok_dim=tok_dim,
                                      dropout=dropout, use_self_attention=False)
        self.sparse.head = nn.Identity()
        self.fuse = nn.Sequential(nn.Linear(2 * tok_dim, tok_dim), nn.LayerNorm(tok_dim), nn.SiLU())
        self.zone_attn = ZoneSelfAttention(tok_dim, n_heads=self_attn_heads, dropout=dropout) \
            if use_self_attention else None
        self.head = nn.Sequential(
            nn.Linear(tok_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.sparse_dropout = float(sparse_dropout)

    # --- a két ág zónatokenje (a D és az F forward-jának a fej előtti része, változatlanul)
    def dense_tokens(self, inputs):
        m = self.dense
        sp = inputs['spatial']                                     # (B, T, R, AZ)
        B, T, R, A = sp.shape
        Z = self.n_zones
        f = m.spatial_encoder(sp.reshape(B * T, 1, R, A))
        z = m.roi(f)
        z = m.proj(z).reshape(B, T, Z, -1).permute(0, 2, 1, 3)
        seq = z.reshape(B * Z, T, z.shape[-1])
        out = m.temporal(seq)[0] if m.is_lstm else m.temporal(seq)
        ctx = out.mean(dim=1).reshape(B, Z, -1)
        st = torch.cat([m.resp_stats(inputs['resp_power']), m.resp_stats(inputs['resp_ratio'])], dim=-1)
        return torch.cat([ctx, m.stat_proj(st)], dim=-1)          # (B, Z, 144)

    def sparse_tokens(self, inputs):
        m = self.sparse
        x = inputs['pc_feat']
        valid = inputs['pc_valid'] > 0.5
        zone = inputs['pc_zone'].long()
        Z = self.n_zones
        h = m.point_mlp(x)
        zid = torch.arange(Z, device=x.device)
        oh = (zone[:, :, None] == zid[None, None, :]) & valid[:, :, None]
        ohf = oh.float()
        cnt = ohf.sum(1)
        mean = torch.einsum('bkc,bkz->bzc', h, ohf) / cnt.clamp_min(1.0)[..., None]
        neg = torch.finfo(h.dtype).min / 4
        mx = h[:, :, None, :].masked_fill(~oh[..., None], neg).amax(dim=1)
        has = cnt > 0
        mx = torch.where(has[..., None], mx, torch.zeros_like(mx))
        tok = m.pool_proj(torch.cat([mean, mx, torch.log1p(cnt)[..., None]], dim=-1))
        if self.training and self.sparse_dropout > 0:
            drop = torch.rand(has.shape[0], 1, device=x.device) < self.sparse_dropout
            has = has & ~drop
        return torch.where(has[..., None], tok, m.no_point.expand_as(tok))   # (B, Z, 144)

    def forward(self, inputs):
        tok = self.fuse(torch.cat([self.dense_tokens(inputs), self.sparse_tokens(inputs)], dim=-1))
        if self.zone_attn is not None:
            tok = self.zone_attn(tok)
        return self.head(tok).squeeze(-1)                          # (B, Z)


def build(masks_path, n_zones=5, **kw):
    d = np.load(masks_path)
    masks = d['masks']
    if masks.shape[0] != n_zones:
        raise ValueError(f'{masks_path}: {masks.shape[0]} zóna a várt {n_zones} helyett')
    return HybridZoneCPD(masks, n_zones=n_zones, **kw)
