import importlib
import os
import sys
import traceback
from importlib.metadata import entry_points

ENTRY_POINT_GROUP = "babelbrain.plugins"
MODULES_ENV = "BABELBRAIN_PLUGINS"
PATH_ENV = "BABELBRAIN_PLUGIN_PATH"
DISABLE_ENV = "BABELBRAIN_DISABLE_PLUGINS"


def _report(message):
    print(message)
    traceback.print_exc(file=sys.stdout)


def _entry_point_candidates():
    try:
        found = list(entry_points(group=ENTRY_POINT_GROUP))
    except Exception:
        _report("Could not list BabelBrain plugin entry points")
        return []
    return [(entry_point.name, entry_point.load) for entry_point in found]


def _environment_candidates():
    for folder in filter(None, os.environ.get(PATH_ENV, "").split(os.pathsep)):
        if folder not in sys.path:
            sys.path.append(folder)
    names = filter(None, (name.strip() for name in os.environ.get(MODULES_ENV, "").split(",")))
    return [(name, lambda name=name: importlib.import_module(name)) for name in names]


class PluginManager:
    def __init__(self):
        self.plugins = []

    def load(self, app):
        if os.environ.get(DISABLE_ENV, "") not in ("", "0"):
            return
        if os.environ.get("BABEL_SERVER_MODE") == "1":
            return
        for candidates in (_entry_point_candidates(), _environment_candidates()):
            seen = set()
            for name, loader in candidates:
                if name in seen:
                    continue
                seen.add(name)
                try:
                    plugin = loader()
                except Exception:
                    _report("Could not load BabelBrain plugin %s" % name)
                    continue
                if self._call(name, plugin, "register", app):
                    self.plugins.append((name, plugin))

    def notify(self, hook, *args):
        for name, plugin in self.plugins:
            self._call(name, plugin, hook, *args)

    @staticmethod
    def _call(name, plugin, hook, *args):
        function = getattr(plugin, hook, None)
        if function is None:
            return True
        try:
            function(*args)
        except Exception:
            _report("BabelBrain plugin %s failed in %s" % (name, hook))
            return False
        return True
