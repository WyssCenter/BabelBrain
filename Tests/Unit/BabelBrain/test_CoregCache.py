import json
import os
import sys
import tempfile
import threading

import numpy as np
import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
for _p in (_ROOT, os.path.join(_ROOT, 'BabelBrain')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

nibabel = pytest.importorskip('nibabel')
trimesh = pytest.importorskip('trimesh')
pytest.importorskip('SimpleITK')

import BabelDatasetPreps as bdp
import CTZTEProcessing
from FileManager import FileManager

SHAPE = (32, 30, 28)


def _affine(spacing, origin):
    a = np.diag([spacing, spacing, spacing, 1.0])
    a[:3, 3] = origin
    return a


def _head(seed):
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing='ij')
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    return r, rng


def _write_subject(root, seed=0):
    r, rng = _head(seed)
    out = root / 'out'
    m2m = root / 'm2m'
    scans = root / 'scans'
    for d in (out, m2m, scans):
        d.mkdir(parents=True, exist_ok=True)
    t1 = (1000.0 * (r < 0.8) + 50 * rng.random(SHAPE) + 300 * (1 - r)).astype(np.float32)
    affine = _affine(1.0, [-16.0, -15.0, -14.0])
    nibabel.save(nibabel.Nifti1Image(t1, affine), str(m2m / 'T1.nii.gz'))
    nibabel.save(nibabel.Nifti1Image(t1, affine), str(out / 'T1-isotropic.nii.gz'))
    labels = np.zeros(SHAPE + (1,), np.uint16)
    labels[..., 0][r < 0.9] = 5
    labels[..., 0][r < 0.75] = 7
    labels[..., 0][r < 0.6] = 2
    labels[..., 0][r < 0.4] = 1
    nibabel.save(nibabel.Nifti1Image(labels, affine), str(m2m / 'final_tissues.nii.gz'))
    ct = (-1000.0 + 1042 * (r < 0.9) + 1500 * ((r > 0.6) & (r < 0.75)) + 20 * rng.random(SHAPE)).astype(np.float32)
    nibabel.save(nibabel.Nifti1Image(ct, _affine(1.0, [-15.5, -15.0, -14.0])), str(scans / 'ct.nii.gz'))
    zte = (200.0 + 400 * (r < 0.9) - 300 * ((r > 0.6) & (r < 0.75)) + 30 * rng.random(SHAPE)).astype(np.float32)
    nibabel.save(nibabel.Nifti1Image(zte, _affine(1.0, [-15.5, -15.0, -14.0])), str(scans / 'zte.nii.gz'))
    for name, size in (('bone', 20), ('csf', 15), ('skin', 25)):
        trimesh.creation.box(extents=[size] * 3).export(str(m2m / (name + '.stl')))
    return {'out': out, 'm2m': m2m, 'scans': scans}


def _file_manager(subject, ct_type=1, coreg=1, prefix='TargetA_TheraPhas_465kHz_6PPW_', hut=300.0):
    scan = subject['scans'] / ('ct.nii.gz' if ct_type in (1, 4) else 'zte.nii.gz')
    fm = FileManager(simNIBS_dir=str(subject['m2m']), simbNIBS_type='charm',
                     T1_fname=str(subject['m2m'] / 'T1.nii.gz'),
                     T1_iso_fname=str(subject['out'] / 'T1-isotropic.nii.gz'),
                     extra_scan_fname=str(scan), prefix=prefix, current_CT_type=ct_type,
                     coreg=coreg, current_HUT=hut, current_pCT_range=(0.1, 0.6), max_workers=4)
    fm.save_file(file_data=None, filename=fm.output_files['ReuseSimbNIBS'],
                 precursor_files=fm.input_files.values())
    return fm


def _fake_elastix(reference, moving, finalname, ElastixOptimizer='AdaptiveStochasticGradientDescent', bReturnImage=False):
    with tempfile.TemporaryDirectory() as d:
        ref = nibabel.load(CTZTEProcessing._WriteElastixInput(reference, os.path.join(d, 'r.nii')))
        mov = nibabel.load(CTZTEProcessing._WriteElastixInput(moving, os.path.join(d, 'm.nii')))
        data = np.asarray(mov.dataobj, dtype=np.float32)
        out = np.zeros(ref.shape[:3], np.float32)
        n = [min(a, b) for a, b in zip(ref.shape[:3], data.shape[:3])]
        out[:n[0], :n[1], :n[2]] = data[:n[0], :n[1], :n[2]]
        img = nibabel.Nifti1Image(np.round(out).astype(np.int16), ref.affine)
        if bReturnImage:
            return nibabel.Nifti1Image.from_bytes(img.to_bytes())
        nibabel.save(img, finalname)


_N4 = CTZTEProcessing.N4BiasCorrec


def _quick_n4(*args, **kwargs):
    kwargs['convergence'] = {'iters': [3, 3], 'tol': 1e-4}
    return _N4(*args, **kwargs)


@pytest.fixture(autouse=True)
def _no_elastix(monkeypatch):
    monkeypatch.setattr(CTZTEProcessing, 'RunElastix', _fake_elastix)
    monkeypatch.setattr(CTZTEProcessing, 'N4BiasCorrec', _quick_n4)


def _join_markers():
    for t in threading.enumerate():
        if t.name == 'babelbrain-coreg-marker':
            t.join(60)


PARAMS = bdp._CoregParams(1, 'AdaptiveStochasticGradientDescent', False, None)


def _t1(subject):
    return str(subject['out'] / 'T1-isotropic.nii.gz')


def _ct_compute(fm, subject, calls):
    def compute():
        calls.append(1)
        return CTZTEProcessing.CTCorreg(_t1(subject), fm, PARAMS['ElastixOptimizer'])
    return compute


def _mask(fm):
    return fm.nibabel_to_sitk(fm.load_file(fm.input_files['SimbNIBSinput'])) > 0


def _zte_params(ct_type):
    return bdp._CoregParams(ct_type, 'AdaptiveStochasticGradientDescent', False, None)


def _zte_compute(fm, subject, ct_type, calls):
    def compute():
        calls.append(1)
        return CTZTEProcessing.BiasCorrecAndCoreg(_t1(subject), _mask(fm), fm, PARAMS['ElastixOptimizer'],
                                                  bIsPetra=ct_type == 3, bInvertZTE=False)
    return compute


def _digests(files):
    return [bdp._FileDigest(f) for f in files]


def _fresh_ct(subject, **kw):
    fm = _file_manager(subject, **kw)
    calls = []
    rct, entry = bdp._RunCoregCached(fm, _t1(subject), fm.CT_type, PARAMS, False, _ct_compute(fm, subject, calls))
    _join_markers()
    fm.shutdown()
    assert calls == [1] and entry is None
    return fm, rct


def test_marker_names_and_files(tmp_path):
    subject = _write_subject(tmp_path)
    fm = _file_manager(subject, ct_type=1, coreg=1)
    assert bdp._CoregMarker(fm, 1) == str(subject['scans'] / 'ct_InT1_babelbrain_coreg.json')
    assert bdp._CoregCacheFiles(fm, 1) == [fm.output_files[k] for k in ('T1fnameBiasCorrec', 'T1fname_CTRes', 'CTInT1W')]
    for ct_type in (2, 3):
        fz = _file_manager(subject, ct_type=ct_type, coreg=0)
        assert bdp._CoregMarker(fz, ct_type) == str(subject['scans'] / 'zte_InT1_babelbrain_coreg.json')
        assert bdp._CoregCacheFiles(fz, ct_type) == [fz.output_files[k] for k in ('T1fnameBiasCorrec', 'ZTEfnameBiasCorrec', 'ZTEInT1W')]
        fz.shutdown()
    for coreg in (0, 2):
        fc = _file_manager(subject, ct_type=1, coreg=coreg)
        assert bdp._CoregMarker(fc, 1) is None
        fc.shutdown()
    fm.shutdown()


@pytest.mark.parametrize('coreg', [0, 2])
def test_uncached_coreg_modes_always_compute(tmp_path, coreg):
    subject = _write_subject(tmp_path)
    fm = _file_manager(subject, ct_type=1, coreg=coreg)
    calls = []
    for _ in range(2):
        result, entry = bdp._RunCoregCached(fm, _t1(subject), 1, PARAMS, False, lambda: calls.append(1) or 'computed')
        assert result == 'computed' and entry is None
    assert calls == [1, 1]
    assert not list(subject['scans'].glob('*_babelbrain_coreg.json'))
    fm.shutdown()


def test_ct_coreg_reused_across_trajectories(tmp_path):
    subject = _write_subject(tmp_path)
    fm, rct = _fresh_ct(subject)
    files = bdp._CoregCacheFiles(fm, 1)
    marker = bdp._CoregMarker(fm, 1)
    assert os.path.isfile(marker)
    before = _digests(files)

    fm2 = _file_manager(subject, prefix='TargetB_TheraPhas_465kHz_6PPW_')
    calls = []
    result, entry = bdp._RunCoregCached(fm2, _t1(subject), 1, PARAMS, False, _ct_compute(fm2, subject, calls))
    assert calls == [] and result is None and entry is not None
    cached = fm2.load_file(fm2.output_files['CTInT1W'])
    np.testing.assert_array_equal(cached.get_fdata(dtype=np.float32), rct.get_fdata(dtype=np.float32))
    assert np.array_equal(cached.affine, rct.affine)
    fm2.shutdown()
    assert _digests(files) == before

    fm3 = _file_manager(subject, prefix='TargetC_TheraPhas_465kHz_6PPW_')
    calls = []
    bdp._RunCoregCached(fm3, _t1(subject), 1, PARAMS, True, _ct_compute(fm3, subject, calls))
    _join_markers()
    fm3.shutdown()
    assert calls == [1]
    assert _digests(files) == before
    assert os.path.isfile(marker)


@pytest.mark.parametrize('ct_type', [2, 3])
def test_zte_petra_reuse_restores_in_memory_image(tmp_path, ct_type):
    subject = _write_subject(tmp_path)
    fm = _file_manager(subject, ct_type=ct_type, coreg=0)
    calls = []
    result, entry = bdp._RunCoregCached(fm, _t1(subject), ct_type, _zte_params(ct_type), False, _zte_compute(fm, subject, ct_type, calls))
    zte = fm.output_files['ZTEInT1W']
    fresh = fm.load_file(zte)
    _join_markers()
    fm.shutdown()
    assert calls == [1] and entry is None
    assert result == (fm.output_files['T1fnameBiasCorrec'], zte)
    files = bdp._CoregCacheFiles(fm, ct_type)
    before = _digests(files)

    fm2 = _file_manager(subject, ct_type=ct_type, coreg=0, prefix='TargetB_TheraPhas_465kHz_6PPW_')
    calls = []
    result, entry = bdp._RunCoregCached(fm2, _t1(subject), ct_type, _zte_params(ct_type), False, _zte_compute(fm2, subject, ct_type, calls))
    assert calls == [] and entry is not None
    assert bdp._ReuseZTECoreg(fm2, entry) == (fm2.output_files['T1fnameBiasCorrec'], zte)
    reused = fm2.load_file(zte)
    np.testing.assert_array_equal(reused.get_fdata(dtype=np.float32), fresh.get_fdata(dtype=np.float32))
    assert reused.affine.dtype == fresh.affine.dtype
    assert np.array_equal(reused.affine, fresh.affine)
    fm2.shutdown()
    assert _digests(files) == before


def _mutate_nifti(path):
    img = nibabel.load(path)
    data = np.asarray(img.dataobj).copy()
    data.flat[0] += 1
    nibabel.save(nibabel.Nifti1Image(data, img.affine, img.header), path)


@pytest.mark.parametrize('change', ['ct', 't1', 'segmentation', 'stl', 'hut', 'optimizer', 'output', 'marker'])
def test_cache_invalidated_by_input_or_output_changes(tmp_path, change):
    subject = _write_subject(tmp_path)
    fm, _ = _fresh_ct(subject)
    kw = {}
    params = dict(PARAMS)
    if change == 'ct':
        _mutate_nifti(str(subject['scans'] / 'ct.nii.gz'))
    elif change == 't1':
        _mutate_nifti(_t1(subject))
    elif change == 'segmentation':
        _mutate_nifti(str(subject['m2m'] / 'final_tissues.nii.gz'))
    elif change == 'stl':
        trimesh.creation.box(extents=[21] * 3).export(str(subject['m2m'] / 'bone.stl'))
    elif change == 'hut':
        kw['hut'] = 400.0
    elif change == 'optimizer':
        params['ElastixOptimizer'] = 'QuasiNewtonLBFGS'
    elif change == 'output':
        _mutate_nifti(fm.output_files['T1fname_CTRes'])
    elif change == 'marker':
        os.remove(bdp._CoregMarker(fm, 1))
    fm2 = _file_manager(subject, prefix='TargetB_TheraPhas_465kHz_6PPW_', **kw)
    calls = []
    _, entry = bdp._RunCoregCached(fm2, _t1(subject), 1, params, False, _ct_compute(fm2, subject, calls))
    _join_markers()
    fm2.shutdown()
    assert entry is None and calls == [1]
    with open(bdp._CoregMarker(fm2, 1)) as f:
        assert json.load(f)['key']['params'] == params


def test_failed_save_writes_no_marker(tmp_path):
    subject = _write_subject(tmp_path)
    fm = _file_manager(subject)
    calls = []
    inner = _ct_compute(fm, subject, calls)

    def compute():
        out = inner()
        fm.wait_for_file(fm.output_files['CTInT1W'])
        fm.failed_saves.add(fm.output_files['CTInT1W'])
        return out

    bdp._RunCoregCached(fm, _t1(subject), 1, PARAMS, False, compute)
    _join_markers()
    fm.shutdown()
    assert not os.path.exists(bdp._CoregMarker(fm, 1))


def test_stale_marker_removed_before_recomputation(tmp_path):
    subject = _write_subject(tmp_path)
    fm, _ = _fresh_ct(subject)
    marker = bdp._CoregMarker(fm, 1)
    _mutate_nifti(str(subject['scans'] / 'ct.nii.gz'))
    fm2 = _file_manager(subject, prefix='TargetB_TheraPhas_465kHz_6PPW_')
    seen = []

    def compute():
        seen.append(os.path.exists(marker))
        raise RuntimeError('elastix failed')

    with pytest.raises(RuntimeError):
        bdp._RunCoregCached(fm2, _t1(subject), 1, PARAMS, False, compute)
    fm2.shutdown()
    assert seen == [False] and not os.path.exists(marker)


def test_unreadable_input_counts_as_miss(tmp_path, monkeypatch):
    subject = _write_subject(tmp_path)
    fm, _ = _fresh_ct(subject)
    fm2 = _file_manager(subject, prefix='TargetB_TheraPhas_465kHz_6PPW_')
    fm2.wait_for_file(fm2.output_files['ReuseSimbNIBS'])

    def broken(self, filename):
        raise RuntimeError('An error occurred while reading the file')

    monkeypatch.setattr(type(fm2), 'generate_hash', broken)
    assert bdp._CachedCoreg(fm2, _t1(subject), 1, PARAMS, bdp._CoregMarker(fm2, 1)) is None
    fm2.shutdown()


@pytest.mark.filterwarnings('ignore::pytest.PytestUnraisableExceptionWarning')
def test_file_manager_tracks_failed_saves(tmp_path):
    subject = _write_subject(tmp_path)
    fm = _file_manager(subject)
    bad = str(tmp_path / 'missing_dir' / 'x.nii.gz')
    fm.save_file(file_data=nibabel.Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4)), filename=bad)
    fm.wait_for_file(bad)
    good = str(tmp_path / 'x.nii.gz')
    fm.save_file(file_data=nibabel.Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4)), filename=good)
    fm.shutdown()
    assert bad in fm.failed_saves and good not in fm.failed_saves


def test_params_only_include_what_each_path_uses():
    assert bdp._CoregParams(1, 'opt', True, 'CUDA') == {'ElastixOptimizer': 'opt', 'Resample': 'CUDA'}
    assert bdp._CoregParams(4, 'opt', True, None) == {'ElastixOptimizer': 'opt', 'Resample': None}
    assert bdp._CoregParams(2, 'opt', True, 'CUDA') == {'ElastixOptimizer': 'opt', 'bInvertZTE': True}
    assert bdp._CoregParams(3, 'opt', True, 'CUDA') == {'ElastixOptimizer': 'opt'}


@pytest.mark.parametrize('ct_type', [2, 3])
def test_zte_key_ignores_ct_coreg_setting(tmp_path, ct_type):
    subject = _write_subject(tmp_path)
    keys = []
    for coreg in (0, 1):
        fm = _file_manager(subject, ct_type=ct_type, coreg=coreg)
        fm.wait_for_file(fm.output_files['ReuseSimbNIBS'])
        keys.append(bdp._CoregKey(fm, _t1(subject), ct_type, _zte_params(ct_type)))
        fm.shutdown()
    assert keys[0] == keys[1] and keys[0]['coreg'] is None
