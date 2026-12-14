"""
cpd_model.py – a korábbi CoreDualBranchCPD modell (a train_cpd.py 'legacy' modellje).

Csak összehasonlításhoz maradt meg; a kísérletek alapmodellje a cpd_model_zone.ZoneROICPD.
Bemeneti alakok az aggregated_dataset_extractor.py kimenetével:
  spatial  (B, 80, 80, 16)  -> spatial_encoder + AdaptiveAvgPool2d((4,1)) -> 128*4 = 512 / frame
  liveness (B, 80, 80)      -> liveness_encoder                            ->        64 / frame
  fúzió: 576 (egyezik a fused_features_size-zal)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HierarchicalZoneHead(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.occ_head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, 1))
    def forward(self, x):
        logits_occ = self.occ_head(x)
        return logits_occ


class TemporalEncoder(nn.Module):
    """
    Az időbeli dinamikát dolgozza fel: LSTM, vagy use_transformer=True esetén Transformer-kódoló.
    """
    def __init__(self, input_size, hidden_size, num_layers=1, use_transformer=False):
        super().__init__()
        self.use_transformer = use_transformer
        
        if use_transformer:
            # egyetlen Transformer-kódoló réteg
            encoder_layer = nn.TransformerEncoderLayer(d_model=input_size, nhead=4, batch_first=True)
            self.temporal = nn.TransformerEncoder(encoder_layer, num_layers=1)
        else:
            self.temporal = nn.LSTM(
                input_size=input_size, 
                hidden_size=hidden_size, 
                num_layers=num_layers, 
                batch_first=True
            )
            
    def forward(self, x):
        # x alakja: [Batch, Frames, Features]
        if self.use_transformer:
            out = self.temporal(x)
            # a kontextus a teljes szekvencia átlaga
            return out.mean(dim=1) 
        else:
            out, _ = self.temporal(x)
            return out.mean(dim=1)


class CoreDualBranchCPD(nn.Module):
    def __init__(self, n_zones=5):
        super().__init__()
        
        # 1. térbeli (spatial) ág, bemenet: 1 csatorna
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2),
            nn.LeakyReLU(negative_slope=0.01),
            
            nn.Dropout(0.3),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=2),
            nn.LeakyReLU(negative_slope=0.01),

            nn.Dropout(0.3),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope=0.01),

            nn.AdaptiveAvgPool2d((4, 1))
        )
        
        # 2. liveness ág, bemenet: 1 csatorna (range-idő mikromozgás-térkép)
        self.liveness_encoder = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=(3, 5), padding=(1, 2)),
        nn.GroupNorm(1, 16),
        nn.SiLU(),
        # csak a range tengelyen felezünk, az idő (80 frame) marad
        nn.MaxPool2d(kernel_size=(1, 2)), 
        
        nn.Conv2d(16, 32, kernel_size=(3, 3), padding=(1, 1)),
        nn.GroupNorm(1, 32),
        nn.SiLU(),
        nn.MaxPool2d(kernel_size=(1, 2)), 
        
        nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1)),
        nn.GroupNorm(1, 64),
        nn.SiLU(),
        
        # a maradék range felbontást 1-re átlagoljuk az LSTM-hez
        nn.AdaptiveAvgPool2d((80, 1)) 
    )
        # 3. időbeli dinamika (LSTM)
        # frame-enként a spatial ág 128*4 = 512, a liveness ág 64 jellemzőt ad
        fused_features_size = 576 # spatial: 512 + liveness: 64
        
        self.temporal_encoder = TemporalEncoder(
            input_size=fused_features_size, 
            hidden_size=64, 
            num_layers=1,
            use_transformer=False  # True: Transformer-kódoló
        )
        # 4. zónafejek: zónánként egy külön hálózat, ami eldönti, hogy foglalt (1) vagy üres (0)
        self.zone_heads = nn.ModuleList([
            HierarchicalZoneHead(in_features=64) for _ in range(n_zones)
        ])

    def forward(self, inputs):
        
        # inputs['spatial']:  [Batch, 80, R, AZ]
        # inputs['liveness']: [Batch, 80, R]
        
        spatial = inputs['spatial']
        liveness = inputs['liveness']
        
        B, F, R, A= spatial.shape # Batch, Frames(80), Range, Azimut

        # A. spatial: Conv2D frame-enként, ehhez összevonjuk a batch és a frame dimenziót
        s_flat = spatial.view(B * F, 1, R, A) # [B*80, 1, R, AZ]
        s_feat = self.spatial_encoder(s_flat) # [B*80, 128, 4, 1]
        
        # vissza az idődimenzió
        s_seq = s_feat.view(B, F, -1) # [B, 80, 512]

        # B. liveness: Conv2D az egész idősoron, ehhez csatornadimenziót adunk
        l_flat = liveness.unsqueeze(1) # [B, 1, 80, R]
        l_feat = self.liveness_encoder(l_flat) # [B, 64, 80, 1]
        
        # [Batch, Frames, Features] sorrendre rendezzük
        l_seq = l_feat.permute(0, 2, 1, 3).contiguous() # [B, 80, 64, 1]
        l_seq = l_seq.view(B, F, -1) # [B, 80, 64]

        # C. fúzió: a két ág feature-ei frame-enként egymás mellé kerülnek
        combined = torch.cat([s_seq, l_seq], dim=2) # [B, 80, 576]

        # D. időbeli követés (LSTM / Transformer)
        context = self.temporal_encoder(combined) # Kimenet: [B, 64]

        # E. döntés
        zone_logits = []
        for i in range(len(self.zone_heads)):
            logits = self.zone_heads[i](context)
            zone_logits.append(logits)
            
        return zone_logits