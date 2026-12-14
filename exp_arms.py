"""
exp_arms.py - a szakdolgozat kísérleti ágainak (arm) egyetlen, verziózott nyilvántartása.

Minden ág a D (alapmodell) konfigurációjától való eltérésként van megadva, így egy
pillantással látszik, mi változott. A futtató (run_experiments.py) és a tanító (exp_train.py)
kizárólag innen olvassa az ágak definícióját.

Ág-azonosítók: A, B, C, Ciso, D, E1, E2, E3, E4_<beta>, E5, E6_<T'>, I1..I4, F1, F2
Kiegészítő (nem alapértelmezett) ágak: H1 (sűrű-ritka hibrid, cpd_model_hybrid.py), E3np (transzformátor pozíciókódolás nélkül, a
cpd_model_zone eredeti use_transformer=True viselkedése), E6x_<T'> (rövid ablak, légzéstérképek
nélkül, lásd EXPERIMENTS.md).
"""
import copy

ARM_VERSION = '1.0'

# D: az alapmodell. Ezek az értékek megegyeznek a train_cpd.py CLI alapértelmezésével
# (--roi-mode cross_attn, --cross-attn-bias 6.0, önfigyelem be, kemény negatív 3/2).
D_SPEC = dict(
    kind='zone',                   # 'zone' (ZoneROICPD), 'zone_exp' (ZoneROICPDExp), 'legacy',
                                   # 'pointcloud', 'hybrid', 'baseline'
    model_kwargs=dict(roi_mode='cross_attn', cross_attn_bias=6.0, use_self_attention=True),
    input_keys=['spatial', 'resp_power', 'resp_ratio'],
    hard_neg_neighbor_weight=3.0,
    hard_neg_object_weight=2.0,
    crop_frames=None,              # None = a teljes 80 frame-es ablak
    question='KK1-KK4',
    paradigm='Javasolt modell (kereszt-figyelem, BiLSTM, zónák közötti önfigyelem, kemény negatív súlyozás)',
)

E4_BETAS = [0.0, 1.5, 3.0, 6.0, 12.0]
E6_FRAMES = [20, 40, 60]


def _fmt_beta(b):
    return ('%g' % b)


def _arm(base=None, **changes):
    spec = copy.deepcopy(base or D_SPEC)
    mk = changes.pop('model_kwargs', None)
    if mk:
        spec['model_kwargs'] = dict(spec['model_kwargs'], **mk)
    spec.update(changes)
    return spec


ARMS = {
    'A': dict(kind='baseline', model_kwargs={}, input_keys=['spatial', 'liveness', 'resp_power',
                                                            'resp_ratio', 'spatial_static'],
              hard_neg_neighbor_weight=None, hard_neg_object_weight=None, crop_frames=None,
              question='KK2', scene_level_only=True,
              paradigm='Klasszikus gépi tanulás: logisztikus regresszió hat kézi fizikai jellemzőn, jelenetszintű döntés'),
    'B': dict(kind='legacy', model_kwargs={}, input_keys=['spatial', 'liveness'],
              hard_neg_neighbor_weight=3.0, hard_neg_object_weight=2.0, crop_frames=None,
              question='KK4',
              paradigm='Korábbi kétágú modell (CoreDualBranchCPD), globális pooling; BEMENET: spatial + liveness'),
    'C': _arm(model_kwargs=dict(roi_mode='pool', use_self_attention=False),
              hard_neg_neighbor_weight=1.0, hard_neg_object_weight=1.0, question='KK4',
              paradigm='Történeti, kumulatív: kemény ROI-pooling, önfigyelem és kemény negatív súlyozás nélkül'),
    'Ciso': _arm(model_kwargs=dict(roi_mode='pool'), question='KK4',
                 paradigm='Izolált: D, de kemény ROI-poolinggal (a kereszt-figyelem hatása)'),
    'D': _arm(),
    'E1': _arm(model_kwargs=dict(use_self_attention=False), question='KK4',
               paradigm='Abláció: zónák közötti önfigyelem nélkül'),
    'E2': _arm(hard_neg_neighbor_weight=1.0, hard_neg_object_weight=1.0, question='KK4',
               paradigm='Abláció: kemény negatív súlyozás nélkül (zónánkénti kiegyensúlyozás marad)'),
    'E3': _arm(kind='zone_exp', model_kwargs=dict(temporal='transformer', pos_encoding=True),
               question='KK3',
               paradigm='Abláció: BiLSTM helyett transzformátor-kódoló (szinuszos pozíciókódolással)'),
    'E5': _arm(kind='zone_exp', model_kwargs=dict(temporal='mean'), question='KK3',
               paradigm='Abláció: időbeliség nélkül, a zónánkénti frame-jellemzők időátlaga a BiLSTM helyett'),
    'I1': _arm(kind='zone_exp', input_keys=['spatial'], question='KK2',
               paradigm='Bemeneti abláció: csak spatial (légzéstérképek és ZoneStats nélkül)'),
    'I2': _arm(kind='zone_exp', input_keys=['spatial', 'resp_power'], question='KK2',
               paradigm='Bemeneti abláció: spatial + resp_power'),
    'I3': _arm(kind='zone_exp', input_keys=['spatial', 'resp_ratio'], question='KK2',
               paradigm='Bemeneti abláció: spatial + resp_ratio'),
    'I4': _arm(kind='zone_exp', input_keys=['resp_power', 'resp_ratio'], question='KK2',
               paradigm='Bemeneti abláció: csak ZoneStats (spatial ág nélkül)'),
    'F1': dict(kind='pointcloud', model_kwargs=dict(use_self_attention=False),
               input_keys=['pc_feat', 'pc_valid', 'pc_zone'],
               hard_neg_neighbor_weight=3.0, hard_neg_object_weight=2.0, crop_frames=None,
               question='KK1, KK2',
               paradigm='Ritka pontfelhő (CA-CFAR a resp_power térképen, K=64), PointNet-lite, zónánkénti pooling'),
    'F2': dict(kind='pointcloud', model_kwargs=dict(use_self_attention=True),
               input_keys=['pc_feat', 'pc_valid', 'pc_zone'],
               hard_neg_neighbor_weight=3.0, hard_neg_object_weight=2.0, crop_frames=None,
               question='KK1, KK2',
               paradigm='F1 + zónák közötti önfigyelem (a D-vel csak a reprezentációban különbözik)'),
}
for _b in E4_BETAS:
    ARMS[f'E4_{_fmt_beta(_b)}'] = _arm(model_kwargs=dict(cross_attn_bias=_b), question='KK4',
                                      paradigm=f'Abláció: kereszt-figyelem prior erőssége beta={_b:g}')
for _t in E6_FRAMES:
    ARMS[f'E6_{_t}'] = _arm(crop_frames=_t, question='KK3',
                            paradigm=f"Abláció: rövidebb megfigyelési ablak T'={_t} frame "
                                     f"({_t / 10:g} s; a resp_* térképek a 80 frame-es ablakból számoltak)")

# Kiegészítő ágak (nem futnak alapértelmezésben)
EXTRA_ARMS = {
    'E3np': _arm(kind='zone_exp', model_kwargs=dict(temporal='transformer', pos_encoding=False),
                 question='KK3', paradigm='Kiegészítő: transzformátor pozíciókódolás nélkül (eredeti use_transformer=True)'),
}
# H1: a sűrű (D) és a ritka (F) zónatokenek fúziója az önfigyelés előtt (cpd_model_hybrid.py).
# Kiegészítő ág: csak kifejezett --arms H1 kérésre fut, az alapkísérletet nem érinti.
EXTRA_ARMS['H1'] = dict(kind='hybrid',
                        model_kwargs=dict(roi_mode='cross_attn', cross_attn_bias=6.0, use_self_attention=True,
                                          sparse_dropout=0.0),
                        input_keys=['spatial', 'resp_power', 'resp_ratio', 'pc_feat', 'pc_valid', 'pc_zone'],
                        hard_neg_neighbor_weight=3.0, hard_neg_object_weight=2.0, crop_frames=None,
                        question='KK1, KK2',
                        paradigm='Hibrid: a D és az F2 zónatokenjeinek fúziója a zónák közötti önfigyelés előtt')
for _t in E6_FRAMES:
    EXTRA_ARMS[f'E6x_{_t}'] = _arm(kind='zone_exp', input_keys=['spatial'], crop_frames=_t, question='KK3',
                                   paradigm=f"Kiegészítő: T'={_t}, csak spatial (nincs 8 s-os légzéstérkép-szivárgás)")

# Azonos konfigurációjú ágak: nem futnak újra, az eredményük a hivatkozott ágé.
ALIASES = {'E4_6': 'D'}

DEFAULT_ORDER = (['A', 'B', 'C', 'Ciso', 'D', 'E1', 'E2', 'E3']
                 + [f'E4_{_fmt_beta(b)}' for b in E4_BETAS] + ['E5']
                 + [f'E6_{t}' for t in E6_FRAMES] + ['I1', 'I2', 'I3', 'I4', 'F1', 'F2'])


def get_arm(arm_id):
    if arm_id in ARMS:
        spec = copy.deepcopy(ARMS[arm_id])
    elif arm_id in EXTRA_ARMS:
        spec = copy.deepcopy(EXTRA_ARMS[arm_id])
    else:
        raise KeyError(f'Ismeretlen ág: {arm_id!r}. Ismert: {DEFAULT_ORDER + sorted(EXTRA_ARMS)}')
    spec['arm'] = arm_id
    spec['arm_version'] = ARM_VERSION
    spec.setdefault('scene_level_only', False)
    return spec


def expand_arms(expr):
    """'all' | 'A,B,E4' | 'E4_3,E6' -> konkrét ág-azonosítók listája (E4/E6 csoportként is)."""
    if expr in (None, '', 'all'):
        return list(DEFAULT_ORDER)
    out = []
    for tok in [t.strip() for t in expr.split(',') if t.strip()]:
        if tok == 'E4':
            out += [f'E4_{_fmt_beta(b)}' for b in E4_BETAS]
        elif tok == 'E6':
            out += [f'E6_{t}' for t in E6_FRAMES]
        elif tok == 'E':
            out += [a for a in DEFAULT_ORDER if a.startswith('E')]
        elif tok == 'I':
            out += ['I1', 'I2', 'I3', 'I4']
        elif tok == 'F':
            out += ['F1', 'F2']
        else:
            get_arm(tok)
            out.append(tok)
    seen = set()
    return [a for a in out if not (a in seen or seen.add(a))]


if __name__ == '__main__':
    for a in DEFAULT_ORDER + sorted(EXTRA_ARMS):
        s = get_arm(a)
        print(f"{a:7s} {s['kind']:10s} {str(s['model_kwargs']):70s} {'+'.join(s['input_keys']):35s} "
              f"crop={s['crop_frames']} hn={s['hard_neg_neighbor_weight']}/{s['hard_neg_object_weight']}"
              f"{'  -> alias: ' + ALIASES[a] if a in ALIASES else ''}")
