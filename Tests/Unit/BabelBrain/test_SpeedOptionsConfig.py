import os
import sys

import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
for _p in (_ROOT, os.path.join(_ROOT, 'BabelBrain')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

pytest.importorskip('PySide6.QtWidgets')
pytest.importorskip('BabelViscoFDTD')

from Options.Options import ApplyAdvancedConfig, DefaultAdvancedConfig, OptionalParams
import scripting

TX = ['Single', 'CTX_500']


class _FakeBB:
    def __init__(self):
        self.Config = {}
        self._AllTransducers = TX


class TestAdvancedOptionDefaults:
    def test_defaults_present(self):
        op = OptionalParams(TX)
        assert op.GridSoSBasis == 'shear'
        assert op.AlphaCFL == 0.5
        assert op.BHTEdt == 0.01
        assert {'GridSoSBasis', 'AlphaCFL', 'BHTEdt'} <= set(op.keys())

    def test_default_config_endpoint_has_speed_options(self):
        cfg = DefaultAdvancedConfig(TX)
        assert (cfg['GridSoSBasis'], cfg['AlphaCFL'], cfg['BHTEdt']) == ('shear', 0.5, 0.01)

    def test_old_config_gets_defaults_and_keeps_values(self):
        old = {'TrabecularProportion': 0.8}
        ApplyAdvancedConfig(old, TX)
        assert (old['GridSoSBasis'], old['AlphaCFL'], old['BHTEdt']) == ('shear', 0.5, 0.01)
        saved = {'GridSoSBasis': 'longitudinal', 'AlphaCFL': 0.8, 'BHTEdt': 0.05}
        ApplyAdvancedConfig(saved, TX)
        assert (saved['GridSoSBasis'], saved['AlphaCFL'], saved['BHTEdt']) == ('longitudinal', 0.8, 0.05)
        ApplyAdvancedConfig(saved, TX, force=True)
        assert (saved['GridSoSBasis'], saved['AlphaCFL'], saved['BHTEdt']) == ('shear', 0.5, 0.01)


class TestRemoteThermalCarryover:
    def _make(self, tmp_path, names):
        for n in names:
            (tmp_path / n).write_text('')
        return str(tmp_path) + os.sep

    def test_default_mode_ignores_fast_mode_files(self, tmp_path):
        RunServerCalculation = pytest.importorskip('RunServerCalculation')
        prefix = self._make(tmp_path, [
            'sub_Tx_500kHz_6PPW_DataForSim-ThermalField-Duration-40.h5',
            'sub_Tx_500kHz_6PPW_DataForSim-dt0.050s-ThermalField-Duration-40.h5',
            'sub_Tx_500kHz_6PPW_LSoS_DataForSim-ThermalField-Duration-40.h5',
            'sub_Tx_500kHz_6PPW_CFL0.80_DataForSim-ThermalField-Duration-40.h5'])
        files = RunServerCalculation.thermal_carryover_files({}, prefix + 'sub_Tx_500kHz_6PPW_')
        assert [os.path.basename(f) for f in files] == ['sub_Tx_500kHz_6PPW_DataForSim-ThermalField-Duration-40.h5']

    def test_fast_mode_selects_matching_files(self, tmp_path):
        RunServerCalculation = pytest.importorskip('RunServerCalculation')
        prefix = self._make(tmp_path, [
            'sub_Tx_500kHz_6PPW_LSoS_DataForSim-ThermalField-Duration-40.h5',
            'sub_Tx_500kHz_6PPW_LSoS_DataForSim-dt0.050s-ThermalField-Duration-40.h5',
            'sub_Tx_500kHz_6PPW_LSoS_CFL0.80_DataForSim-dt0.050s-ThermalField-Duration-40.h5'])
        files = RunServerCalculation.thermal_carryover_files({}, prefix + 'sub_Tx_500kHz_6PPW_LSoS_', 0.05)
        assert [os.path.basename(f) for f in files] == ['sub_Tx_500kHz_6PPW_LSoS_DataForSim-dt0.050s-ThermalField-Duration-40.h5']


class TestScriptingSpeedOptions:
    def test_set_speed_options(self):
        bb = _FakeBB()
        scripting.set_speed_options(bb, grid_sos_basis='longitudinal', alpha_cfl=0.8, bhte_dt=0.05)
        assert bb.Config == {'GridSoSBasis': 'longitudinal', 'AlphaCFL': 0.8, 'BHTEdt': 0.05}

    def test_none_keeps_values(self):
        bb = _FakeBB()
        bb.Config['AlphaCFL'] = 0.7
        scripting.set_speed_options(bb)
        assert bb.Config == {'AlphaCFL': 0.7}

    @pytest.mark.parametrize('kw', [{'grid_sos_basis': 'long'}, {'alpha_cfl': 1.0}, {'alpha_cfl': 1.2}, {'bhte_dt': 0.5}])
    def test_invalid_values_refused(self, kw):
        with pytest.raises(ValueError):
            scripting.set_speed_options(_FakeBB(), **kw)

    def test_reset_restores_defaults(self):
        bb = _FakeBB()
        scripting.set_speed_options(bb, grid_sos_basis='longitudinal', alpha_cfl=0.9, bhte_dt=0.1)
        scripting.reset_advanced_config(bb)
        assert (bb.Config['GridSoSBasis'], bb.Config['AlphaCFL'], bb.Config['BHTEdt']) == ('shear', 0.5, 0.01)

    def test_exposed_to_scripts(self):
        assert scripting.make_namespace()['set_speed_options'] is scripting.set_speed_options
