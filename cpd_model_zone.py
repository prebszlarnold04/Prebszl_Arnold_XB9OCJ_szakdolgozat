"""
cpd_model_zone.py – zóna-ROI alapú CPD modell, zónák közötti self-attentionnel.

Miért ez a felépítés (a korábbi CoreDualBranchCPD out-of-fold macro-AUROC-ja 0.495 volt, vagyis
zónaszinten nem jobb a véletlennél):
  * A régi modell AdaptiveAvgPool2d((4,1))-gyel kiátlagolta a teljes azimut tengelyt, a liveness ág
    pedig a range tengelyt. Mind az 5 fej ugyanazt a 64 elemű vektort kapta, így csak a bias-ukban
    különbözhettek, zónát meghatározni nem lehetett.
  * Itt a konvolúciós jellemzőtérkép megtartja a (range, azimut) felbontást, és minden zóna a saját
    ROI-jából kap jellemzőt (a zone_map.npz maszkjai alapján).
  * A fej súlyai közösek a zónák között, a zónaidentitást egy tanulható beágyazás adhatja (alapból
    ki van kapcsolva, lásd lent). Így a D és az FP zóna (12-12 felvétel) is tanul az RR sok felvételéből.
  * A resp_power / resp_ratio térképek (R, EL, AZ) zónánkénti statisztikaként szintén bekerülnek.

A hibaelemzés szerint a keresztvalidáció szimmetrikus
"kereszteződést" mutatott D<->FP és RC<->{RL,RR} között (a téves pozitívok 90-95%-ánál a szomszéd
zónában ült valaki). Ez a ROI-k fizikai átfedéséből és a konvolúció megosztott receptív mezejéből
jön, így ha a zónák egymástól függetlenül döntenek, az szerkezetileg hibás. Két mechanizmus kezeli:
  1. ZoneSelfAttention (alapból be): a zóna-tokenek a fej előtt egy kicsi, 5 elemű self-attention
     réteget kapnak, hogy "kimagyarázhassák" egymást.
  2. ROICrossAttention (roi_mode='cross_attn', ez az alapértelmezés): a kemény ROI-pooling helyett minden zóna
     egy tanulható query, ami a teljes térképre figyel; a kalibrált maszk csak prior (additív bias),
     nem kemény határ. Erősebb, de kevés adatnál (D/FP: 12-12 felvétel) nagyobb a túltanulás és az
     elcsúszás kockázata; az óvatosságot a bias_scale szabályozza. A kemény ROI-pooling a roi_mode='pool'.

Bemenet (a dataloader kulcsai):
    spatial     (B, T, R, AZ)     mikromozgás range-azimut, dB, normalizált
    resp_power  (B, R, EL, AZ)    légzéssáv-teljesítmény, dB, normalizált
    resp_ratio  (B, R, EL, AZ)    légzés-periodicitás, normalizált
Kimenet: (B, n_zones) logit
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def masks_to_az(masks):
    """(Z, R, EL, AZ) -> (Z, R, AZ): az elevációt maximummal vetítjük (a spatial ág 2D)."""
    return torch.as_tensor(np.asarray(masks, dtype=np.float32)).amax(dim=2)


class ROIPool(nn.Module):
    """Maszkkal súlyozott pooling: (B, C, R', AZ') + (Z, R', AZ') -> (B, Z, 2C).
    Átlag és maximum is, mert a légzéscsúcs lokális (max), a jelenlét kiterjedt (átlag).

    roi_jitter: tanítás közben a maszkot +-k range-binnel véletlenszerűen elcsúsztatjuk. A
    zónatérkép 1-2 felvételből készült, tehát a határai bizonytalanok; jitter nélkül a fej egy
    pixelpontos régióhoz tanul hozzá, ami kevés adatnál erős túltanulás."""
    def __init__(self, masks_az, roi_jitter=1):
        super().__init__()
        self.register_buffer('m_full', masks_az)                 # (Z, R, AZ)
        self.roi_jitter = roi_jitter

    def forward(self, feat):
        B, C, Rp, Ap = feat.shape
        mf = self.m_full
        if self.training and self.roi_jitter:
            k = int(torch.randint(-self.roi_jitter, self.roi_jitter + 1, (1,)).item())
            if k:
                mf = torch.roll(mf, k, dims=1)
        m = F.adaptive_avg_pool2d(mf.unsqueeze(1), (Rp, Ap)).squeeze(1)            # (Z, R', AZ')
        w = m / (m.sum(dim=(1, 2), keepdim=True) + 1e-6)
        avg = torch.einsum('bcra,zra->bzc', feat, w)
        hard = (m > 0).float()
        mx = (feat.unsqueeze(1) * hard[None, :, None] - 1e4 * (1 - hard[None, :, None])).amax(dim=(-2, -1))
        return torch.cat([avg, mx], dim=-1)                      # (B, Z, 2C)


class ROICrossAttention(nn.Module):
    """A ROIPool alternatívája: kemény maszk helyett minden zóna egy tanulható query, ami a teljes
    range-azimut térképre figyel. A kalibrált zónatérkép csak prior (additív bias a logitokon), nem
    kemény határ, így a modell finomíthatja a zónahatárokat, ha a tanítójel elég erős hozzá.

    bias_scale: mekkora a kezdeti "ragaszkodás" a kalibrált maszkhoz. A log(mask) a maszkon kívül
    kb. -9.2 (mask=1e-4), a bias_scale ezt szorozza. Nagy értéknél (alapból 6.0) a softmax
    gyakorlatilag nullázza a maszkon kívüli súlyokat, tehát induláskor közel a ROIPool viselkedését
    adja. Kisebb bias_scale-lel szabadabb, de kevés adatnál (D/FP: 12-12 felvétel) kockázatosabb.
    """
    def __init__(self, masks_az, c_spatial, roi_jitter=1, bias_scale=6.0):
        super().__init__()
        Z = masks_az.shape[0]
        self.register_buffer('m_full', masks_az)                 # (Z, R, AZ)
        self.roi_jitter = roi_jitter
        self.bias_scale = bias_scale
        self.q = nn.Parameter(torch.randn(Z, c_spatial) * 0.02)
        self.k_proj = nn.Linear(c_spatial, c_spatial)
        self.v_proj = nn.Linear(c_spatial, c_spatial)
        self.last_attn = None                                    # (B, Z, R'*AZ') diagnosztikához

    def forward(self, feat):
        B, C, Rp, Ap = feat.shape
        Z = self.q.shape[0]
        mf = self.m_full
        if self.training and self.roi_jitter:
            k = int(torch.randint(-self.roi_jitter, self.roi_jitter + 1, (1,)).item())
            if k:
                mf = torch.roll(mf, k, dims=1)
        m = F.adaptive_avg_pool2d(mf.unsqueeze(1), (Rp, Ap)).squeeze(1)            # (Z, R', AZ')
        bias = torch.log(m.clamp_min(1e-4)).reshape(Z, Rp * Ap) * self.bias_scale  # (Z, N)

        flat = feat.reshape(B, C, Rp * Ap).permute(0, 2, 1)                        # (B, N, C)
        k_ = self.k_proj(flat)
        v_ = self.v_proj(flat)
        logits = torch.einsum('zc,bnc->bzn', self.q, k_) / (C ** 0.5) + bias[None]
        attn = torch.softmax(logits, dim=-1)
        avg = torch.einsum('bzn,bnc->bzc', attn, v_)                               # (B, Z, C)
        hard = (m > 0).float()
        mx = (feat.unsqueeze(1) * hard[None, :, None] - 1e4 * (1 - hard[None, :, None])).amax(dim=(-2, -1))
        self.last_attn = attn.detach()
        return torch.cat([avg, mx], dim=-1)                      # (B, Z, 2C)


class SpatialEncoder(nn.Module):
    """Frame-enkénti 2D enkóder, amely megtartja a (range, azimut) felbontást."""
    def __init__(self, c_out=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.MaxPool2d((2, 1)),                                # R/2, AZ
            nn.Conv2d(16, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.MaxPool2d((2, 1)),                                # R/4, AZ
            nn.Conv2d(32, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.SiLU(),
        )
        self.c_out = c_out

    def forward(self, x):
        return self.net(x)


class ZoneStats(nn.Module):
    """A (R, EL, AZ) térképekből zónánkénti statisztikák: súlyozott átlag, max, és a maszkon belüli
    csúcs helye (range/azimut) – utóbbi a testtartás-változást is megfogja."""
    def __init__(self, masks):
        super().__init__()
        m = torch.as_tensor(np.asarray(masks, dtype=np.float32))       # (Z, R, EL, AZ)
        self.register_buffer('m', m)
        self.register_buffer('w', m / (m.sum(dim=(1, 2, 3), keepdim=True) + 1e-6))
        self.n_feat = 4

    def forward(self, x):                                              # (B, R, EL, AZ)
        avg = torch.einsum('brea,zrea->bz', x, self.w)
        hard = (self.m > 0).float()
        masked = x.unsqueeze(1) * hard[None] - 1e4 * (1 - hard[None])
        flat = masked.flatten(2)
        mx, idx = flat.max(dim=2)
        R, E, A = x.shape[1:]
        r_pos = (idx // (E * A)).float() / R
        a_pos = (idx % A).float() / A
        return torch.stack([avg, mx, r_pos, a_pos], dim=-1)            # (B, Z, 4)


class ZoneSelfAttention(nn.Module):
    """5 zóna-token közötti self-attention réteg (transformer-encoder-blokk), a fej előtt.

    Azért kell, mert a hibaelemzés szerint a téves pozitívok szimmetrikusan a szomszéd zóna
    foglaltságával korrelálnak (D<->FP a FP-negatívok 95%-ánál, RC<->{RL,RR} a negatívok kb.
    50%-ánál, jóval a véletlen alapszint fölött). Ha a zónák egymástól függetlenül döntenek, ezt
    nem tudják kijavítani. Itt minden zóna-token látja a többi 4 zóna összefoglalóját (ctx +
    resp-statisztika), mielőtt a saját logitját meghatározza, így megtanulhatja például, hogy "ha a
    szomszédom jele erősebb az enyémnél, valószínűleg csak az ő áthallását látom".

    Olcsó: Z=5 token, nincs kvadratikus komplexitási gond. A self.last_attn a (B,Z,Z) súlymátrix,
    tanítás/kiértékelés után diagnosztikához (pl. wandb heatmap) elérhető.
    """
    def __init__(self, dim, n_heads=4, dropout=0.1):
        super().__init__()
        if dim % n_heads != 0:
            n_heads = 1 if dim % 2 else 2
        self.mha = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(2 * dim, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.last_attn = None                                    # (B, Z, Z)

    def forward(self, x):                                        # (B, Z, D)
        a, w = self.mha(x, x, x, need_weights=True, average_attn_weights=True)
        self.last_attn = w.detach()
        x = self.norm1(x + self.drop(a))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class ZoneROICPD(nn.Module):  # cross-attention: jobb a recallja, ami CPD-nél fontosabb lehet a precisionnél
    def __init__(self, masks, n_zones=5, c_spatial=64, hidden=96, zone_emb=0,
                 use_transformer=False, dropout=0.5, roi_jitter=1,
                 roi_mode='cross_attn', cross_attn_bias=6.0,
                 use_self_attention=True, self_attn_heads=4):
        super().__init__()
        self.n_zones = n_zones
        self.spatial_encoder = SpatialEncoder(c_spatial)
        masks_az = masks_to_az(masks)
        if roi_mode == 'cross_attn':
            self.roi = ROICrossAttention(masks_az, c_spatial, roi_jitter=roi_jitter,
                                         bias_scale=cross_attn_bias)
        elif roi_mode == 'pool':
            self.roi = ROIPool(masks_az, roi_jitter=roi_jitter)
        else:
            raise ValueError(f"roi_mode: 'pool' vagy 'cross_attn' várt, kaptam: {roi_mode!r}")
        self.roi_mode = roi_mode
        self.resp_stats = ZoneStats(masks)

        self.proj = nn.Sequential(nn.Linear(2 * c_spatial, hidden), nn.LayerNorm(hidden), nn.SiLU())
        if use_transformer:
            layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=4, batch_first=True,
                                               dim_feedforward=2 * hidden, dropout=dropout)
            self.temporal = nn.TransformerEncoder(layer, num_layers=1)
            self.is_lstm = False
        else:
            self.temporal = nn.LSTM(hidden, hidden // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.is_lstm = True

        # 2 térkép (resp_power, resp_ratio) x 4 statisztika
        self.stat_proj = nn.Sequential(nn.Linear(2 * self.resp_stats.n_feat, hidden // 2),
                                       nn.LayerNorm(hidden // 2), nn.SiLU())

        tok_dim = hidden + hidden // 2                            # ctx + stat összefűzve
        self.use_self_attention = use_self_attention
        self.zone_attn = ZoneSelfAttention(tok_dim, n_heads=self_attn_heads, dropout=dropout) \
            if use_self_attention else None

        # zone_emb=0 (alapból): nincs zónabeágyazás, ez szándékos. Beágyazással a közös fej zónánként
        # külön priort tanulhat ("a D ülésen soha nincs senki"), és a D/FP/RC zóna, amelyhez kevés
        # felvétel van, korábban pont ezt a degenerált megoldást tanulta meg (out-of-fold AUROC a
        # véletlen alatt). Beágyazás nélkül a fej csak a ROI tartalmából dönthet, így az RR sok
        # felvételén tanult mintázat átvihető.
        self.zone_emb = nn.Embedding(n_zones, zone_emb) if zone_emb > 0 else None
        head_in = tok_dim + (zone_emb if self.zone_emb is not None else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, inputs):
        sp = inputs['spatial']                                         # (B, T, R, AZ)
        B, T, R, A = sp.shape
        Z = self.n_zones
        f = self.spatial_encoder(sp.reshape(B * T, 1, R, A))           # (B*T, C, R', AZ')
        z = self.roi(f)                                                # (B*T, Z, 2C)
        z = self.proj(z).reshape(B, T, Z, -1).permute(0, 2, 1, 3)      # (B, Z, T, H)
        H = z.shape[-1]
        seq = z.reshape(B * Z, T, H)
        if self.is_lstm:
            out, _ = self.temporal(seq)
        else:
            out = self.temporal(seq)
        ctx = out.mean(dim=1).reshape(B, Z, -1)                        # (B, Z, H)

        st = torch.cat([self.resp_stats(inputs['resp_power']),
                        self.resp_stats(inputs['resp_ratio'])], dim=-1)   # (B, Z, 8)
        st = self.stat_proj(st)

        token = torch.cat([ctx, st], dim=-1)                           # (B, Z, tok_dim)
        if self.zone_attn is not None:
            token = self.zone_attn(token)                              # zónák "kimagyarázzák" egymást

        parts = [token]
        if self.zone_emb is not None:
            parts.append(self.zone_emb(torch.arange(Z, device=sp.device))[None].expand(B, -1, -1))
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)         # (B, Z)


def build(masks_path, n_zones=5, **kw):
    d = np.load(masks_path)
    masks = d['masks']
    if masks.shape[0] != n_zones:
        raise ValueError(f'{masks_path}: {masks.shape[0]} zóna a várt {n_zones} helyett')
    empty = [i for i in range(n_zones) if masks[i].sum() == 0]
    if empty:
        print(f'[!] üres ROI maszk a(z) {empty} zónáknál – ezekre a modell nem tud lokalizálni')
    return ZoneROICPD(masks, n_zones=n_zones, **kw)


if __name__ == '__main__':
    import sys
    mp = sys.argv[1] if len(sys.argv) > 1 else 'zone_map.npz'
    B, T, R, AZ, EL = 3, 80, 80, 16, 8
    x = {'spatial': torch.randn(B, T, R, AZ),
         'resp_power': torch.randn(B, R, EL, AZ),
         'resp_ratio': torch.randn(B, R, EL, AZ)}
    for mode in ('pool', 'cross_attn'):
        print(f'--- roi_mode={mode} ---')
        m = build(mp, roi_mode=mode)
        y = m(x)
        print('kimenet:', tuple(y.shape), '| paraméterek:', sum(p.numel() for p in m.parameters()))
        y.sum().backward()
        print('gradiens OK:', all(p.grad is not None for p in m.parameters() if p.requires_grad))
        if m.zone_attn is not None:
            print('zóna self-attention súlyok alakja:', tuple(m.zone_attn.last_attn.shape))
        if hasattr(m.roi, 'last_attn') and m.roi.last_attn is not None:
            print('ROI cross-attention súlyok alakja:', tuple(m.roi.last_attn.shape))