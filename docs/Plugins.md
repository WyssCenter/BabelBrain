# BabelBrain plugins

BabelBrain can load optional plugins that add their own tabs or react when results are ready.
Without plugins installed, nothing changes.

## Discovery

BabelBrain loads plugins once per main window, at the end of its set-up and before the window is
shown, from two sources:

1. Python packages that declare an entry point in the `babelbrain.plugins` group, for example in
   the plugin's `pyproject.toml`:

   ```toml
   [project.entry-points."babelbrain.plugins"]
   myplugin = "myplugin.babelbrain"
   ```

2. Modules named in the `BABELBRAIN_PLUGINS` environment variable (comma-separated). Folders listed
   in `BABELBRAIN_PLUGIN_PATH` (separated like `PATH`) are added to the import path first. Use this
   with the standalone (PyInstaller) application, which cannot see packages installed with pip.

Set `BABELBRAIN_DISABLE_PLUGINS=1` to start BabelBrain without any plugin. Plugins are not loaded in
server mode (`BABEL_SERVER_MODE=1`). They are loaded when BabelBrain runs a script with
`--execute`, including `--headless`, so `register` must not assume a visible window.

## Hooks

A plugin is any object (usually a module) with some of these functions. All are optional.

| Function | When it is called |
|---|---|
| `register(app)` | once, after the main window and the Step 1-3 tabs exist |
| `on_step2_results(app, trajectory)` | when Step 2 results of a trajectory are shown, after a run or when cached results are reloaded; for phased arrays also each time another focus is selected |
| `on_step3_results(app, trajectory)` | when Step 3 results of a trajectory are loaded, after a run or when cached results are reloaded |

Merged (combined-trajectory) results do not trigger a hook. Keep hook functions fast; they run in the
GUI thread.

`app` is the main `BabelBrain` widget. A plugin can add a tab with
`app.Widget.tabWidget.addTab(widget, "My tab")` and read the session settings from `app.Config`.

A plugin that raises an exception is reported in the BabelBrain output pane and skipped; it never
stops BabelBrain. A plugin whose `register` fails is not called again.

## Security

Plugins run inside BabelBrain with its full permissions, including in the signed macOS and Windows
applications. Anyone who can set the environment variables above can make BabelBrain run their code.
Only install plugins you trust.
