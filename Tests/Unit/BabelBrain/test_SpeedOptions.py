import os
import sys

import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
for _p in (_ROOT, os.path.join(_ROOT, 'BabelBrain')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Utils import speed_options as so


class TestSpeedOptionDefaults:
    def test_default_values(self):
        assert so.SPEED_OPTION_DEFAULTS == {'GridSoSBasis': 'shear', 'AlphaCFL': 0.5, 'BHTEdt': 0.01}

    def test_empty_config_resolves_to_defaults_with_no_tags(self):
        opts = so.ResolveSpeedOptions({})
        assert opts['GridSoSBasis'] == 'shear'
        assert opts['AlphaCFL'] == 0.5
        assert opts['BHTEdt'] == 0.01
        assert opts['MaskTag'] == ''
        assert opts['AcousticTag'] == ''
        assert opts['TimingTag'] == ''
        assert opts['Warning'] is None
        assert so.IsDefaultSpeedOptions(opts)

    def test_explicit_defaults_have_no_tags(self):
        cfg = dict(so.SPEED_OPTION_DEFAULTS, bUseCT=True)
        opts = so.ResolveSpeedOptions(cfg)
        assert (opts['MaskTag'], opts['AcousticTag'], opts['TimingTag']) == ('', '', '')
        assert so.BHTEdtTag(0.01) == ''
        assert so.AlphaCFLTag(0.5) == ''
        assert so.GridSoSTag('shear') == ''


class TestSpeedOptionValidation:
    @pytest.mark.parametrize('value', [0.5, 0.75, 0.9, '0.8'])
    def test_alpha_cfl_accepted(self, value):
        assert so.ValidateAlphaCFL(value) == float(value)

    @pytest.mark.parametrize('value', [0.49, 0.91, 1.0, 0.0, -1, 'fast', None, True])
    def test_alpha_cfl_rejected(self, value):
        with pytest.raises(ValueError):
            so.ValidateAlphaCFL(value)

    @pytest.mark.parametrize('value', [0.01, 0.05, 0.1])
    def test_bhte_dt_accepted(self, value):
        assert so.ValidateBHTEdt(value) == value

    @pytest.mark.parametrize('value', [0.005, 0.11, 1.0, 0, None])
    def test_bhte_dt_rejected(self, value):
        with pytest.raises(ValueError):
            so.ValidateBHTEdt(value)

    @pytest.mark.parametrize('value', ['Shear', 'long', '', None])
    def test_grid_basis_rejected(self, value):
        with pytest.raises(ValueError):
            so.ValidateGridSoSBasis(value)

    def test_values_rounded_to_tag_precision(self):
        assert so.ValidateAlphaCFL(0.8049) == 0.8
        assert so.ValidateBHTEdt(0.05004) == 0.05
        opts = so.ResolveSpeedOptions({'AlphaCFL': 0.5000001, 'BHTEdt': 0.0100001})
        assert so.IsDefaultSpeedOptions(opts)

    def test_resolve_rejects_out_of_range_config(self):
        with pytest.raises(ValueError):
            so.ResolveSpeedOptions({'AlphaCFL': 1.5})


class TestEffectiveGridBasis:
    def test_longitudinal_kept_for_ct_inputs(self):
        opts = so.ResolveSpeedOptions({'GridSoSBasis': 'longitudinal', 'bUseCT': True})
        assert opts['GridSoSBasis'] == 'longitudinal'
        assert opts['Warning'] is None
        assert opts['MaskTag'] == 'LSoS_'

    def test_longitudinal_ignored_with_warning_without_ct(self):
        opts = so.ResolveSpeedOptions({'GridSoSBasis': 'longitudinal', 'bUseCT': False})
        assert opts['GridSoSBasis'] == 'shear'
        assert opts['Warning']
        assert opts['MaskTag'] == ''

    def test_longitudinal_ignored_for_homogenous_medium_with_shear(self):
        opts = so.ResolveSpeedOptions({'GridSoSBasis': 'longitudinal', 'bUseCT': True,
                                       'bForceHomogenousMedium': True,
                                       'HomogenousMediumValues': {'ShearSoS': 1000.0}})
        assert opts['GridSoSBasis'] == 'shear'
        assert opts['Warning']

    def test_longitudinal_kept_for_homogenous_medium_without_shear(self):
        opts = so.ResolveSpeedOptions({'GridSoSBasis': 'longitudinal', 'bUseCT': True,
                                       'bForceHomogenousMedium': True,
                                       'HomogenousMediumValues': {'ShearSoS': 0.0}})
        assert opts['GridSoSBasis'] == 'longitudinal'


class TestCacheKeys:
    def _tags(self, **cfg):
        opts = so.ResolveSpeedOptions(dict({'bUseCT': True}, **cfg))
        return opts['MaskTag'], opts['AcousticTag'], opts['TimingTag']

    def test_grid_basis_changes_all_keys(self):
        default = self._tags()
        fast = self._tags(GridSoSBasis='longitudinal')
        assert all(d != f for d, f in zip(default, fast))

    def test_cfl_changes_acoustic_but_not_mask_key(self):
        default = self._tags()
        fast = self._tags(AlphaCFL=0.8)
        assert fast[0] == default[0]
        assert fast[1] != default[1]
        assert fast[1] == 'CFL0.80_'

    def test_dt_changes_only_timing_key(self):
        default = self._tags()
        fast = self._tags(BHTEdt=0.05)
        assert fast[:2] == default[:2]
        assert fast[2] != default[2]
        assert so.BHTEdtTag(0.05) == '-dt0.050s'

    def test_distinct_values_give_distinct_keys(self):
        keys = {self._tags(GridSoSBasis=g, AlphaCFL=a, BHTEdt=d)
                for g in ('shear', 'longitudinal') for a in (0.5, 0.75, 0.9) for d in (0.01, 0.05, 0.1)}
        assert len(keys) == 2 * 3 * 3

    def test_combined_acoustic_tag(self):
        assert self._tags(GridSoSBasis='longitudinal', AlphaCFL=0.9)[1] == 'LSoS_CFL0.90_'
