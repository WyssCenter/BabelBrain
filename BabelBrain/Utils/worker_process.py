import sys
import threading
import multiprocessing.spawn as _mp_spawn

_LOCAL = threading.local()
_INSTALL_LOCK = threading.Lock()
_ORIGINAL_PREPARATION = None


def _PreparationWithoutMain(name):
    data = _ORIGINAL_PREPARATION(name)
    if getattr(_LOCAL, 'skip_main', False):
        data.pop('init_main_from_path', None)
        data.pop('init_main_from_name', None)
    return data


def _Install():
    global _ORIGINAL_PREPARATION
    with _INSTALL_LOCK:
        if _ORIGINAL_PREPARATION is None:
            _ORIGINAL_PREPARATION = _mp_spawn.get_preparation_data
            _mp_spawn.get_preparation_data = _PreparationWithoutMain
    return _mp_spawn.get_preparation_data is _PreparationWithoutMain


def StartWorkerProcess(process):
    if getattr(sys, 'frozen', False) or not hasattr(_mp_spawn, 'get_preparation_data') or not _Install():
        process.start()
        return
    previous = getattr(_LOCAL, 'skip_main', False)
    _LOCAL.skip_main = True
    try:
        process.start()
    finally:
        _LOCAL.skip_main = previous
