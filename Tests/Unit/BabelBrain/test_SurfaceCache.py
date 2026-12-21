import os
import sys

import numpy as np
import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
for _p in (_ROOT, os.path.join(_ROOT, 'BabelBrain')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

nibabel = pytest.importorskip('nibabel')
trimesh = pytest.importorskip('trimesh')

import BabelDatasetPreps as bdp
from FileManager import FileManager


def _setup(tmp_path):
    m2m = tmp_path / 'm2m'
    m2m.mkdir()
    seg = m2m / 'final_tissues.nii.gz'
    nibabel.save(nibabel.Nifti1Image(np.arange(24, dtype=np.uint16).reshape(2, 3, 4, 1), np.eye(4)), str(seg))
    t1 = m2m / 'T1.nii.gz'
    nibabel.save(nibabel.Nifti1Image(np.zeros((2, 3, 4), np.float32), np.eye(4)), str(t1))
    fm = FileManager(simNIBS_dir=str(m2m), simbNIBS_type='charm', T1_fname=str(t1), T1_iso_fname=str(t1),
                     extra_scan_fname=None, prefix='', current_CT_type=0, max_workers=2)
    stls = [fm.output_files[k] for k in ('Skin_STL', 'CSF_STL', 'Skull_STL')]
    meshes = []
    for i, f in enumerate(stls):
        m = trimesh.creation.icosphere(2 + i)
        m.vertices = m.vertices * (10.0 + i) + np.array([0.1234567891, -2.718281828, 3.14159265358])
        assert not np.array_equal(m.vertices, m.vertices.astype(np.float32))
        fm.save_file(file_data=m, filename=f)
        meshes.append(m)
    return fm, str(seg), stls, meshes, bdp._SurfaceMarker(str(seg))


def _write(fm, seg, stls, meshes, marker):
    bdp._WriteSurfaceMarker(fm, seg, stls, meshes, marker)
    fm.shutdown()


def test_exact_meshes_restored_on_reuse(tmp_path):
    fm, seg, stls, meshes, marker = _setup(tmp_path)
    _write(fm, seg, stls, meshes, marker)
    assert os.path.isfile(marker)
    assert all(os.path.isfile(bdp._ExactMeshName(f)) for f in stls)
    assert bdp._SurfacesReusable(seg, stls, marker)
    fm2 = FileManager(simNIBS_dir=os.path.dirname(seg), simbNIBS_type='charm', T1_fname=seg, T1_iso_fname=seg,
                      extra_scan_fname=None, prefix='', current_CT_type=0, max_workers=2)
    assert bdp._LoadExactSurfaces(fm2, stls)
    for f, m in zip(stls, meshes):
        got = fm2.load_file(f)
        fresh = m.copy()
        assert got.vertices.dtype == fresh.vertices.dtype
        np.testing.assert_array_equal(got.vertices, fresh.vertices)
        np.testing.assert_array_equal(got.faces, fresh.faces)
        np.testing.assert_array_equal(got.voxelized(0.7).fill().points, fresh.voxelized(0.7).fill().points)
        from_stl = trimesh.load_mesh(f)
        assert not np.array_equal(np.sort(from_stl.vertices, axis=0), np.sort(fresh.vertices, axis=0))
    fm2.shutdown()


@pytest.mark.parametrize('change', ['segmentation', 'stl', 'npz', 'missing_npz', 'old_marker'])
def test_surface_marker_invalidated(tmp_path, change):
    fm, seg, stls, meshes, marker = _setup(tmp_path)
    _write(fm, seg, stls, meshes, marker)
    if change == 'segmentation':
        nibabel.save(nibabel.Nifti1Image(np.ones((2, 3, 4, 1), np.uint16), np.eye(4)), seg)
    elif change == 'stl':
        trimesh.creation.box().export(stls[1])
    elif change == 'npz':
        bdp._SaveExactMesh(trimesh.creation.box(), bdp._ExactMeshName(stls[2]))
    elif change == 'missing_npz':
        os.remove(bdp._ExactMeshName(stls[0]))
    elif change == 'old_marker':
        with open(marker, 'w') as f:
            f.write('\n'.join(['surfaces-v1'] + [bdp._FileDigest(x) for x in [seg] + stls]))
    assert not bdp._SurfacesReusable(seg, stls, marker)


def test_failed_stl_save_writes_no_marker(tmp_path):
    fm, seg, stls, meshes, marker = _setup(tmp_path)
    fm.wait_for_file(stls[0])
    fm.failed_saves.add(stls[0])
    _write(fm, seg, stls, meshes, marker)
    assert not os.path.exists(marker)
    assert not os.path.exists(bdp._ExactMeshName(stls[0]))


def test_corrupt_npz_is_a_miss(tmp_path):
    fm, seg, stls, meshes, marker = _setup(tmp_path)
    _write(fm, seg, stls, meshes, marker)
    with open(bdp._ExactMeshName(stls[1]), 'wb') as f:
        f.write(b'not a zip')
    fm2 = FileManager(simNIBS_dir=os.path.dirname(seg), simbNIBS_type='charm', T1_fname=seg, T1_iso_fname=seg,
                      extra_scan_fname=None, prefix='', current_CT_type=0, max_workers=2)
    assert not bdp._LoadExactSurfaces(fm2, stls)
    assert not any(f in fm2.saved_objects for f in stls)
    fm2.shutdown()
