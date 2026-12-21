GRID_SOS_SHEAR = 'shear'
GRID_SOS_LONGITUDINAL = 'longitudinal'
GRID_SOS_BASES = (GRID_SOS_SHEAR, GRID_SOS_LONGITUDINAL)
DEFAULT_GRID_SOS_BASIS = GRID_SOS_SHEAR

DEFAULT_ALPHA_CFL = 0.5
MIN_ALPHA_CFL = 0.5
MAX_ALPHA_CFL = 0.9

DEFAULT_BHTE_DT = 0.01
MIN_BHTE_DT = 0.01
MAX_BHTE_DT = 0.1

SPEED_OPTION_DEFAULTS = {
    'GridSoSBasis': DEFAULT_GRID_SOS_BASIS,
    'AlphaCFL': DEFAULT_ALPHA_CFL,
    'BHTEdt': DEFAULT_BHTE_DT,
}


def ValidateGridSoSBasis(value):
    if value not in GRID_SOS_BASES:
        raise ValueError('GridSoSBasis must be one of %s, got %r' % (GRID_SOS_BASES, value))
    return value


def _ValidateRange(name, value, lo, hi):
    if isinstance(value, bool):
        raise ValueError('%s must be a number, got %r' % (name, value))
    try:
        fvalue = float(value)
    except (TypeError, ValueError):
        raise ValueError('%s must be a number, got %r' % (name, value))
    if not (lo <= fvalue <= hi):
        raise ValueError('%s must be between %g and %g, got %g' % (name, lo, hi, fvalue))
    return fvalue


def ValidateAlphaCFL(value):
    return round(_ValidateRange('AlphaCFL', value, MIN_ALPHA_CFL, MAX_ALPHA_CFL), 2)


def ValidateBHTEdt(value):
    return round(_ValidateRange('BHTEdt', value, MIN_BHTE_DT, MAX_BHTE_DT), 3)


def ValidateSpeedOptions(GridSoSBasis=DEFAULT_GRID_SOS_BASIS,
                         AlphaCFL=DEFAULT_ALPHA_CFL,
                         BHTEdt=DEFAULT_BHTE_DT):
    return {'GridSoSBasis': ValidateGridSoSBasis(GridSoSBasis),
            'AlphaCFL': ValidateAlphaCFL(AlphaCFL),
            'BHTEdt': ValidateBHTEdt(BHTEdt)}


def IsDefaultAlphaCFL(AlphaCFL):
    return round(float(AlphaCFL), 6) == DEFAULT_ALPHA_CFL


def IsDefaultBHTEdt(BHTEdt):
    return round(float(BHTEdt), 6) == DEFAULT_BHTE_DT


def GridSoSTag(GridSoSBasis):
    if ValidateGridSoSBasis(GridSoSBasis) == GRID_SOS_LONGITUDINAL:
        return 'LSoS_'
    return ''


def AlphaCFLTag(AlphaCFL):
    if IsDefaultAlphaCFL(AlphaCFL):
        return ''
    return 'CFL%.2f_' % float(AlphaCFL)


def BHTEdtTag(BHTEdt):
    if IsDefaultBHTEdt(BHTEdt):
        return ''
    return '-dt%.3fs' % float(BHTEdt)


def MaskTag(GridSoSBasis):
    return GridSoSTag(GridSoSBasis)


def AcousticTag(GridSoSBasis, AlphaCFL):
    return GridSoSTag(GridSoSBasis) + AlphaCFLTag(AlphaCFL)


def EffectiveGridSoSBasis(GridSoSBasis, bUseCT, bForceHomogenousMedium=False, HomogenousShearSoS=0.0):
    ValidateGridSoSBasis(GridSoSBasis)
    if GridSoSBasis != GRID_SOS_LONGITUDINAL:
        return GridSoSBasis, None
    if not bUseCT:
        return GRID_SOS_SHEAR, ('Longitudinal grid sizing is only available with CT, ZTE, PETRA or density '
                                'inputs (materials without shear). The T1W-only skull model uses shear, '
                                'so the grid is sized from the shear speed of sound instead.')
    if bForceHomogenousMedium and float(HomogenousShearSoS) > 0:
        return GRID_SOS_SHEAR, ('Longitudinal grid sizing ignored: the forced homogenous medium has a '
                                'non-zero shear speed of sound, so the grid is sized from the shear speed of sound.')
    return GridSoSBasis, None


def ResolveSpeedOptions(Config):
    opts = ValidateSpeedOptions(Config.get('GridSoSBasis', DEFAULT_GRID_SOS_BASIS),
                                Config.get('AlphaCFL', DEFAULT_ALPHA_CFL),
                                Config.get('BHTEdt', DEFAULT_BHTE_DT))
    HomogenousShearSoS = (Config.get('HomogenousMediumValues') or {}).get('ShearSoS', 0.0)
    opts['GridSoSBasis'], opts['Warning'] = EffectiveGridSoSBasis(opts['GridSoSBasis'],
                                                                  bool(Config.get('bUseCT', False)),
                                                                  bool(Config.get('bForceHomogenousMedium', False)),
                                                                  HomogenousShearSoS)
    opts['MaskTag'] = MaskTag(opts['GridSoSBasis'])
    opts['AcousticTag'] = AcousticTag(opts['GridSoSBasis'], opts['AlphaCFL'])
    opts['TimingTag'] = opts['AcousticTag'] + ('' if IsDefaultBHTEdt(opts['BHTEdt']) else 'dt%.3fs_' % opts['BHTEdt'])
    return opts


def IsDefaultSpeedOptions(opts):
    return (opts['GridSoSBasis'] == DEFAULT_GRID_SOS_BASIS and
            IsDefaultAlphaCFL(opts['AlphaCFL']) and
            IsDefaultBHTEdt(opts['BHTEdt']))
