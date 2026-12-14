"""Közös tesztkörnyezet: a repó gyökere a sys.path-on, és egy munkamenetenként egyszer
legenerált szintetikus adathalmaz (zónatérképpel és pontfelhővel)."""
import os
import sys
import contextlib
import io
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope='session')
def synth_dir(tmp_path_factory):
    import make_synthetic_dataset as msd
    import calibrate_zones as cz
    from label_parser_zala import load_window_labels
    from extract_pointcloud import extract_all
    d = str(tmp_path_factory.mktemp('synth'))
    msd.make(d, windows_per_rec=4)
    with contextlib.redirect_stdout(io.StringIO()):
        df = load_window_labels(os.path.join(d, 'labels_windows.csv'), d)
        cz.build_zone_map(df, d, d)
        extract_all(d)
    return d


@pytest.fixture(scope='session')
def synth_df(synth_dir):
    from label_parser_zala import load_window_labels
    with contextlib.redirect_stdout(io.StringIO()):
        return load_window_labels(os.path.join(synth_dir, 'labels_windows.csv'), synth_dir)
