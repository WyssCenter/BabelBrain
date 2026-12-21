import os
import sys
import types

import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
for _p in (_ROOT, os.path.join(_ROOT, 'BabelBrain')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

np = pytest.importorskip('numpy')
pytest.importorskip('BabelViscoFDTD')

from Utils import speed_options as so
from TranscranialModeling.babel_integration import babel_integration_helpers as helpers
from TranscranialModeling.babel_integration.integration_templates import babel_integration_base as base
from ThermalModeling import CalculateTemperatureEffects as cte


def _reference_smallest_sos(frequency):
    sel = helpers.MatFreq[frequency]
    sos = sel['Water'][1]
    for k in sel:
        if sel[k][1] < sos:
            sos = sel[k][1]
        if sel[k][2] > 0 and sel[k][2] < sos:
            sos = sel[k][2]
    return np.min([sos, helpers.DensityToSSoSPichardo(1000.0)])


class TestGridSizing:
    @pytest.mark.parametrize('frequency', [250e3, 465e3, 500e3])
    def test_default_unchanged(self, frequency):
        helpers.GetSmallestSOS(frequency)
        assert helpers.GetSmallestSOS(frequency, bShear=True) == _reference_smallest_sos(frequency)
        assert helpers.GetGridSOS(frequency) == helpers.GetSmallestSOS(frequency, bShear=True)
        assert helpers.GetGridSOS(frequency, 'shear') == helpers.GetSmallestSOS(frequency, bShear=True)

    @pytest.mark.parametrize('frequency', [250e3, 500e3])
    def test_longitudinal_uses_only_longitudinal_speeds(self, frequency):
        sel = helpers.MatFreq.setdefault(frequency, helpers.CalcMaterialFreq(frequency))
        expected = min(v[1] for v in sel.values())
        assert helpers.GetGridSOS(frequency, 'longitudinal') == expected
        assert helpers.GetGridSOS(frequency, 'longitudinal') > helpers.GetGridSOS(frequency, 'shear')


class _FakeConditions:
    def __init__(self, materials):
        self._materials = np.array(materials, dtype=np.float64)
        self._Frequency = 500e3

    def ReturnArrayMaterial(self):
        return self._materials


class TestUpdateConditionsGuard:
    def test_longitudinal_refused_with_shear_materials(self):
        fake = _FakeConditions([[1000.0, 1500.0, 0.0, 0.0, 0.0],
                                [1850.0, 2800.0, 1500.0, 100.0, 50.0]])
        with pytest.raises(ValueError, match='without shear'):
            base.SimulationConditionsBASE.UpdateConditions(fake, None, AlphaCFL=0.5,
                                                           GridSoSBasis='longitudinal')

    def test_invalid_basis_refused(self):
        fake = _FakeConditions([[1000.0, 1500.0, 0.0, 0.0, 0.0]])
        with pytest.raises(ValueError):
            base.SimulationConditionsBASE.UpdateConditions(fake, None, GridSoSBasis='long')


class _StopSim(Exception):
    pass


class _RecordingRunSim(base.RUN_SIM_BASE):
    def __init__(self):
        self.kwargs = None

    def CreateSimObject(self, **kwargs):
        self.kwargs = kwargs
        raise _StopSim()


@pytest.fixture
def no_gpu_init(monkeypatch):
    monkeypatch.setattr(base, 'bGPU_INITIALIZED', True, raising=False)


def _dry_run(tmp_path, **kwargs):
    (tmp_path / 'sub').mkdir(exist_ok=True)
    return _RecordingRunSim().RunCases(targets=['sub_Single'], ID='sub', basedir=str(tmp_path) + os.sep,
                                       basePPW=[6], Frequencies=[500e3], bDryRun=True, **kwargs)


class TestRunCasesNames:
    def test_default_names_unchanged(self, tmp_path, no_gpu_init):
        names = _dry_run(tmp_path)
        assert [os.path.basename(n) for n in names] == ['sub_Single_500kHz_6PPW_DataForSim.h5']
        names = _dry_run(tmp_path, AlphaCFL=0.5, GridSoSBasis='shear')
        assert [os.path.basename(n) for n in names] == ['sub_Single_500kHz_6PPW_DataForSim.h5']

    def test_fast_names_tagged(self, tmp_path, no_gpu_init):
        names = _dry_run(tmp_path, AlphaCFL=0.8, GridSoSBasis='longitudinal')
        assert [os.path.basename(n) for n in names] == ['sub_Single_500kHz_6PPW_LSoS_CFL0.80_DataForSim.h5']

    @pytest.mark.parametrize('cfg', [{}, {'GridSoSBasis': 'longitudinal'}, {'AlphaCFL': 0.9},
                                     {'GridSoSBasis': 'longitudinal', 'AlphaCFL': 0.9}])
    def test_names_match_gui_prefix(self, tmp_path, no_gpu_init, cfg):
        opts = so.ResolveSpeedOptions(dict({'bUseCT': True}, **cfg))
        names = _dry_run(tmp_path, AlphaCFL=opts['AlphaCFL'], GridSoSBasis=opts['GridSoSBasis'])
        gui_prefix = 'sub_Single_500kHz_6PPW_' + opts['AcousticTag']
        assert os.path.basename(names[0]) == gui_prefix + 'DataForSim.h5'

    def test_invalid_cfl_refused(self, tmp_path, no_gpu_init):
        with pytest.raises(ValueError):
            _dry_run(tmp_path, AlphaCFL=1.0)

    @pytest.mark.parametrize('cfg,mask', [({}, 'sub_Single_500kHz_6PPW_BabelViscoInput.nii.gz'),
                                          ({'AlphaCFL': 0.8}, 'sub_Single_500kHz_6PPW_BabelViscoInput.nii.gz'),
                                          ({'GridSoSBasis': 'longitudinal'}, 'sub_Single_500kHz_6PPW_LSoS_BabelViscoInput.nii.gz')])
    def test_options_reach_simulation_object(self, tmp_path, no_gpu_init, cfg, mask):
        (tmp_path / 'sub').mkdir(exist_ok=True)
        runner = _RecordingRunSim()
        with pytest.raises(_StopSim):
            runner.RunCases(targets=['sub_Single'], ID='sub', basedir=str(tmp_path) + os.sep,
                            basePPW=[6], Frequencies=[500e3], **cfg)
        assert runner.kwargs['AlphaCFL'] == cfg.get('AlphaCFL', 0.5)
        assert runner.kwargs['GridSoSBasis'] == cfg.get('GridSoSBasis', 'shear')
        assert os.path.basename(runner.kwargs['MASKFNAME']) == mask


class TestOutputFileNames:
    def test_default_unchanged(self):
        a = helpers.OutputFileNames('/d/m.nii.gz', 'sub_Tx', 500e3, 6, 'Foc1_', False)
        b = helpers.OutputFileNames('/d/m.nii.gz', 'sub_Tx', 500e3, 6, 'Foc1_', False, '')
        assert a == b
        assert a['outName'] == 'sub_Tx_500kHz_6PPW_Foc1_'
        assert base.OutputFileNames('/d/m.nii.gz', 'sub_Tx', 500e3, 6, 'Foc1_', False) == a

    def test_tag_changes_every_name(self):
        a = helpers.OutputFileNames('/d/m.nii.gz', 'sub_Tx', 500e3, 6, 'Foc1_', True)
        b = helpers.OutputFileNames('/d/m.nii.gz', 'sub_Tx', 500e3, 6, 'Foc1_', True, 'LSoS_')
        assert all(a[k] != b[k] for k in a)
        assert b['DataForSim'].endswith('sub_Tx_500kHz_6PPW_LSoS_Foc1_Water_DataForSim.h5')


class TestThermal:
    def test_constants_match_shared_module(self):
        assert cte.DEFAULT_BHTE_DT == so.DEFAULT_BHTE_DT
        assert cte.MIN_BHTE_DT == so.MIN_BHTE_DT
        assert cte.MAX_BHTE_DT == so.MAX_BHTE_DT
        for dt in (0.01, 0.02, 0.05, 0.1):
            assert cte.BHTEdtTag(dt) == so.BHTEdtTag(dt)

    def test_default_name_unchanged(self):
        name = cte.GetThermalOutName('/d/sub_DataForSim.h5', 40, 40, 0.3, 5.0, 1500, 1)
        assert name == '/d/sub_DataForSim-ThermalField-Duration-40-DurationOff-40-DC-300-Isppa-5.0W-PRF-1500Hz'
        assert cte.GetThermalOutName('/d/sub_DataForSim.h5', 40, 40, 0.3, 5.0, 1500, 1, 0.01) == name

    def test_dt_changes_name_and_consolidated_name(self):
        default = cte.GetThermalOutName('/d/sub_DataForSim.h5', 40, 40, 0.3, 5.0, 1500, 2)
        fast = cte.GetThermalOutName('/d/sub_DataForSim.h5', 40, 40, 0.3, 5.0, 1500, 2, 0.05)
        assert fast != default
        assert fast.split('-Duration-')[0] != default.split('-Duration-')[0]
        assert '-dt0.050s-ThermalField' in fast

    def test_dt_changes_multifocus_name(self):
        f = '/d/sub__Steer_X_1.0_Y_0.0_Z_0.0_DataForSim.h5'
        assert cte.GetThermalOutName(f, 40, 40, 0.3, 5.0, 1500, 1) != cte.GetThermalOutName(f, 40, 40, 0.3, 5.0, 1500, 1, 0.1)

    @pytest.mark.parametrize('dt', [0.0, 0.005, 0.2])
    def test_dt_validation(self, dt):
        with pytest.raises(ValueError):
            cte.ValidateBHTEdt(dt)

    @pytest.mark.parametrize('dt', [0.01, 0.02, 0.03, 0.05, 0.06, 0.1])
    @pytest.mark.parametrize('duration', [0.03, 0.1, 1.0, 40.0])
    def test_monitoring_factor_at_least_one(self, dt, duration):
        assert cte.GetMonitoringFactor(dt, int((duration + .001) / dt)) >= 1

    def test_monitoring_factor_default_unchanged(self):
        assert cte.GetMonitoringFactor(0.01, int((40 + .001) / 0.01)) == 5
        assert cte.GetMonitoringFactor(0.01, 3) == 1

    def test_durations_must_be_multiples_of_dt(self):
        cte.CheckDurationsMultipleOfDt(0.1, DurationUS=0.3, DurationOff=40.0, PauseBetweenGroupedSonications=0.0)
        cte.CheckDurationsMultipleOfDt(0.05, DurationUS=30.0, DurationOff=0.25)
        with pytest.raises(ValueError, match='DurationUS'):
            cte.CheckDurationsMultipleOfDt(0.1, DurationUS=0.25)
        with pytest.raises(ValueError, match='DurationOff'):
            cte.CheckDurationsMultipleOfDt(0.03, DurationUS=0.3, DurationOff=40.0)

    def test_effective_duty_cycle_check(self):
        assert cte.CheckEffectiveDutyCycle(0.3, 3, 7) == pytest.approx(0.3)
        with pytest.raises(ValueError, match='duty cycle'):
            cte.CheckEffectiveDutyCycle(0.3, 1, 3)

    def test_validate_rounds(self):
        assert cte.ValidateBHTEdt(0.05004) == 0.05

    def test_stability_number(self):
        water = {'Conductivity': [0.6], 'Density': [1000.0], 'SpecificHeat': [4178.0]}
        assert cte.BHTEStabilityNumber(water, 0.54e-3, 0.1) < 1 / 6
        assert cte.BHTEStabilityNumber(water, 0.2e-3, 0.1) >= 1 / 6
