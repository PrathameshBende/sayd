/* prefs.js - Preferences window for the sayd extension.
 *
 * Provides a Settings UI (Adwaita) backed by GSettings, and writes the
 * resulting configuration to ~/.config/sayd/config.json so the
 * Python daemon can pick it up. After saving, sends "reload-config" to
 * the daemon's control socket if it's already running, so changes apply
 * without a restart.
 */

import Adw from 'gi://Adw';
import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import Gtk from 'gi://Gtk';
import Gdk from 'gi://Gdk';

import {ExtensionPreferences, gettext as _} from 'resource:///org/gnome/Shell/Extensions/js/extensions/prefs.js';

const SOCKET_PATH = GLib.build_filenamev([
    GLib.get_home_dir(), '.local', 'share', 'sayd', 'control.sock',
]);

const CONFIG_PATH = GLib.build_filenamev([
    GLib.get_home_dir(), '.config', 'sayd', 'config.json',
]);

const ENGINES = ['parakeet', 'parakeet-cpu', 'whisper'];
const ENGINE_LABELS = ['Parakeet (GPU, recommended)', 'Parakeet (CPU only)', 'Whisper'];

const WHISPER_MODELS = [
    'tiny.en', 'base.en', 'small.en', 'medium.en', 'distil-large-v3.5', 'large-v3-turbo',
];

export default class saydPreferences extends ExtensionPreferences {
    fillPreferencesWindow(window) {
        const settings = this.getSettings();

        window.set_default_size(560, 640);

        // -----------------------------------------------------------
        // Page: General
        // -----------------------------------------------------------
        const generalPage = new Adw.PreferencesPage({
            title: _('General'),
            icon_name: 'preferences-system-symbolic',
        });
        window.add(generalPage);

        // --- Hotkey group ---
        const hotkeyGroup = new Adw.PreferencesGroup({
            title: _('Hotkey'),
            description: _('Global keyboard shortcut to start/stop recording'),
        });
        generalPage.add(hotkeyGroup);

        const hotkeyRow = new Adw.ActionRow({
            title: _('Toggle recording'),
            subtitle: _('Click "Set Shortcut" then press a key combination'),
        });
        hotkeyGroup.add(hotkeyRow);

        const hotkeyLabel = new Gtk.ShortcutLabel({
            disabled_text: _('Unset'),
            valign: Gtk.Align.CENTER,
        });
        const currentBinding = settings.get_strv('toggle-recording');
        hotkeyLabel.set_accelerator(currentBinding[0] || '');
        hotkeyRow.add_suffix(hotkeyLabel);

        const setShortcutButton = new Gtk.Button({
            label: _('Set Shortcut'),
            valign: Gtk.Align.CENTER,
        });
        hotkeyRow.add_suffix(setShortcutButton);

        setShortcutButton.connect('clicked', () => {
            const dialog = new Adw.MessageDialog({
                transient_for: window,
                heading: _('Set Shortcut'),
                body: _('Press a key combination, or Escape to cancel.'),
            });
            dialog.add_response('cancel', _('Cancel'));
            dialog.set_default_response('cancel');

            const eventControl = new Gtk.EventControllerKey();
            dialog.add_controller(eventControl);

            eventControl.connect('key-pressed', (_widget, keyval, keycode, state) => {
                if (keyval === 65307) { // Escape
                    dialog.close();
                    return true;
                }

                // Ignore lone modifier presses.
                const modifierKeyvals = [
                    65505, 65506, // Shift L/R
                    65507, 65508, // Control L/R
                    65513, 65514, // Alt L/R
                    65515, 65516, // Super L/R
                ];
                if (modifierKeyvals.includes(keyval))
                    return true;

                const mask = state & Gtk.accelerator_get_default_mod_mask();
                const accel = Gtk.accelerator_name(keyval, mask);

                if (accel) {
                    settings.set_strv('toggle-recording', [accel]);
                    hotkeyLabel.set_accelerator(accel);
                }
                dialog.close();
                return true;
            });

            dialog.present();
        });

        // --- Model group ---
        const modelGroup = new Adw.PreferencesGroup({
            title: _('Transcription Engine'),
            description: _('Parakeet (GPU): about half the errors of Whisper small.en, ~0.1 s per sentence, leaves the CPU free; uses the CPU automatically if the GPU is unavailable. Parakeet (CPU only): same text, no GPU, but keeps the CPU busy while transcribing. Whisper: older engine, more errors; larger models are more accurate but slower.'),
        });
        generalPage.add(modelGroup);

        const engineRow = new Adw.ComboRow({
            title: _('Engine'),
            model: Gtk.StringList.new(ENGINE_LABELS),
        });
        modelGroup.add(engineRow);
        const engineIdx = ENGINES.indexOf(settings.get_string('engine'));
        engineRow.selected = engineIdx >= 0 ? engineIdx : 0;
        engineRow.connect('notify::selected', () => {
            settings.set_string('engine', ENGINES[engineRow.selected]);
        });

        const modelRow = new Adw.ComboRow({
            title: _('Whisper model'),
            subtitle: _('faster-whisper model name'),
            model: Gtk.StringList.new(WHISPER_MODELS),
        });
        modelGroup.add(modelRow);

        const currentModel = settings.get_string('model');
        const modelIdx = WHISPER_MODELS.indexOf(currentModel);
        modelRow.selected = modelIdx >= 0 ? modelIdx : WHISPER_MODELS.indexOf('small.en');

        modelRow.connect('notify::selected', () => {
            settings.set_string('model', WHISPER_MODELS[modelRow.selected]);
        });

        const cpuFallbackRow = new Adw.SwitchRow({
            title: _('Fall back to CPU'),
            subtitle: _('If the GPU is unavailable (e.g. after a driver update), use the CPU instead of failing'),
        });
        modelGroup.add(cpuFallbackRow);
        settings.bind('cpu-fallback', cpuFallbackRow, 'active', Gio.SettingsBindFlags.DEFAULT);

        // Grey out options that don't apply to the selected engine.
        const syncEngineRows = () => {
            const engine = settings.get_string('engine');
            modelRow.sensitive = engine === 'whisper';
            cpuFallbackRow.sensitive = engine !== 'parakeet-cpu';
        };
        settings.connect('changed::engine', syncEngineRows);
        syncEngineRows();

        // --- Vocabulary group ---
        const vocabGroup = new Adw.PreferencesGroup({
            title: _('Custom Words'),
            description: _('Names and terms the model should prefer, separated by commas (e.g. your name, show titles, project names)'),
        });
        generalPage.add(vocabGroup);

        const vocabRow = new Adw.EntryRow({
            title: _('Words and names'),
            show_apply_button: true,
            text: settings.get_string('vocabulary'),
        });
        vocabRow.connect('apply', () => settings.set_string('vocabulary', vocabRow.text));
        vocabGroup.add(vocabRow);

        // -----------------------------------------------------------
        // Page: Audio
        // -----------------------------------------------------------
        const audioPage = new Adw.PreferencesPage({
            title: _('Audio'),
            icon_name: 'audio-input-microphone-symbolic',
        });
        window.add(audioPage);

        // --- Input device group ---
        const deviceGroup = new Adw.PreferencesGroup({
            title: _('Input Device'),
            description: _('Leave empty to use the system default input device'),
        });
        audioPage.add(deviceGroup);

        const deviceModel = Gtk.StringList.new([_('System default')]);
        const deviceRow = new Adw.ComboRow({
            title: _('Microphone'),
            model: deviceModel,
        });
        deviceGroup.add(deviceRow);

        // Keep a parallel array of "values to write to gsettings" for each
        // combo entry (index 0 = "" for system default, others = device name).
        let deviceValues = [''];

        const refreshButton = new Gtk.Button({
            icon_name: 'view-refresh-symbolic',
            valign: Gtk.Align.CENTER,
            tooltip_text: _('Refresh device list (requires the daemon to be running)'),
        });
        deviceGroup.set_header_suffix(refreshButton);

        const populateDevices = (devices) => {
            // Rebuild the model.
            while (deviceModel.get_n_items() > 0)
                deviceModel.remove(0);

            deviceValues = [''];
            deviceModel.append(_('System default'));

            for (const dev of devices) {
                deviceModel.append(`[${dev.index}] ${dev.name}`);
                deviceValues.push(dev.name);
            }

            // Restore selection based on current setting.
            const current = settings.get_string('input-device');
            const idx = deviceValues.indexOf(current);
            deviceRow.selected = idx >= 0 ? idx : 0;
        };

        const queryDevices = () => {
            const result = sendCommandSync('list-devices');
            if (result === null) {
                deviceRow.subtitle = _('Daemon not running — start recording once, then refresh');
                populateDevices([]);
                return;
            }
            try {
                const devices = JSON.parse(result);
                deviceRow.subtitle = '';
                populateDevices(devices);
            } catch (e) {
                deviceRow.subtitle = _('Could not parse device list');
                populateDevices([]);
            }
        };

        refreshButton.connect('clicked', () => queryDevices());

        deviceRow.connect('notify::selected', () => {
            const idx = deviceRow.selected;
            const value = deviceValues[idx] !== undefined ? deviceValues[idx] : '';
            settings.set_string('input-device', value);
        });

        // Initial population: try live devices, fall back to just showing
        // the currently-configured value as a placeholder entry.
        const initialDevice = settings.get_string('input-device');
        if (initialDevice) {
            deviceModel.append(initialDevice);
            deviceValues.push(initialDevice);
            deviceRow.selected = 1;
        }
        queryDevices();

        // --- Chunking group ---
        const chunkGroup = new Adw.PreferencesGroup({
            title: _('Segmenting'),
            description: _('Speech is transcribed whenever you pause. This caps how long a segment can get if you talk without pausing.'),
        });
        audioPage.add(chunkGroup);

        const chunkRow = new Adw.SpinRow({
            title: _('Maximum segment length (seconds)'),
            subtitle: _('Longer keeps more context; shorter shows text sooner during long run-on speech'),
            adjustment: new Gtk.Adjustment({
                lower: 4.0,
                upper: 28.0,
                step_increment: 0.5,
                page_increment: 1.0,
                value: settings.get_double('chunk-seconds'),
            }),
            digits: 1,
        });
        chunkGroup.add(chunkRow);
        settings.bind('chunk-seconds', chunkRow, 'value', Gio.SettingsBindFlags.DEFAULT);

        // -----------------------------------------------------------
        // Page: Power
        // -----------------------------------------------------------
        const powerPage = new Adw.PreferencesPage({
            title: _('Power'),
            icon_name: 'battery-symbolic',
        });
        window.add(powerPage);

        const idleGroup = new Adw.PreferencesGroup({
            title: _('Auto-shutdown'),
            description: _('Free GPU/CPU resources after a period of inactivity'),
        });
        powerPage.add(idleGroup);

        const neverRow = new Adw.SwitchRow({
            title: _('Never auto-shutdown'),
            subtitle: _('Keep the model loaded indefinitely'),
        });
        idleGroup.add(neverRow);
        settings.bind('idle-timeout-never', neverRow, 'active', Gio.SettingsBindFlags.DEFAULT);

        const timeoutRow = new Adw.SpinRow({
            title: _('Idle timeout (minutes)'),
            subtitle: _('Shut down the daemon after this many minutes of inactivity'),
            adjustment: new Gtk.Adjustment({
                lower: 1,
                upper: 240,
                step_increment: 1,
                page_increment: 5,
                value: settings.get_int('idle-timeout-minutes'),
            }),
        });
        idleGroup.add(timeoutRow);
        settings.bind('idle-timeout-minutes', timeoutRow, 'value', Gio.SettingsBindFlags.DEFAULT);

        settings.bind(
            'idle-timeout-never', timeoutRow, 'sensitive',
            Gio.SettingsBindFlags.INVERT_BOOLEAN,
        );

        // -----------------------------------------------------------
        // Page: Appearance
        // -----------------------------------------------------------
        const appearancePage = new Adw.PreferencesPage({
            title: _('Appearance'),
            icon_name: 'applications-graphics-symbolic',
        });
        window.add(appearancePage);

        const colorGroup = new Adw.PreferencesGroup({
            title: _('Indicator Colors'),
            description: _('Topbar mic icon color for each state'),
        });
        appearancePage.add(colorGroup);

        addColorRow(colorGroup, settings, 'color-idle', _('Idle'));
        addColorRow(colorGroup, settings, 'color-recording', _('Recording'));
        addColorRow(colorGroup, settings, 'color-loading', _('Loading'));

        // -----------------------------------------------------------
        // Page: Logs (real-time, in-app, nothing stored to disk)
        // -----------------------------------------------------------
        const logsPage = new Adw.PreferencesPage({
            title: _('Logs'),
            icon_name: 'utilities-terminal-symbolic',
        });
        window.add(logsPage);

        const logsGroup = new Adw.PreferencesGroup({
            title: _('Live Log Viewer'),
            description: _(
                'Logs are never stored on disk. Press \u201cStart\u201d to stream ' +
                'live output from the daemon. Press \u201cStop\u201d when done.'),
        });
        logsPage.add(logsGroup);

        // ---- ScrolledWindow with a TextView inside a box ----
        const scrolled = new Gtk.ScrolledWindow({
            height_request: 320,
            vexpand: true,
            hscrollbar_policy: Gtk.PolicyType.AUTOMATIC,
            vscrollbar_policy: Gtk.PolicyType.AUTOMATIC,
        });

        const logBuffer = new Gtk.TextBuffer();
        const logView = new Gtk.TextView({
            buffer: logBuffer,
            editable: false,
            cursor_visible: false,
            monospace: true,
            wrap_mode: Gtk.WrapMode.WORD_CHAR,
        });
        scrolled.set_child(logView);

        // Wrap the scroll view in a plain row so it sits inside the group.
        const logViewRow = new Adw.ActionRow();
        // ActionRow doesn't accept arbitrary children in a clean way,
        // so we use a PreferencesGroup with a plain Gtk.Box instead.
        logsGroup.add(logViewRow);

        // Replace the ActionRow with a plain box row by building a separate
        // group that holds just the scroll widget.
        const logScrollGroup = new Adw.PreferencesGroup();
        logsPage.add(logScrollGroup);

        const logBox = new Gtk.Box({
            orientation: Gtk.Orientation.VERTICAL,
            margin_top: 6,
            margin_bottom: 6,
            margin_start: 12,
            margin_end: 12,
        });
        logBox.append(scrolled);
        logScrollGroup.add(logBox);

        // Remove the empty placeholder row we added to logsGroup.
        logsGroup.remove(logViewRow);

        // ---- Control buttons ----
        const buttonBox = new Gtk.Box({
            orientation: Gtk.Orientation.HORIZONTAL,
            spacing: 8,
            halign: Gtk.Align.END,
            margin_top: 4,
            margin_bottom: 4,
            margin_start: 12,
            margin_end: 12,
        });

        const startLogButton = new Gtk.Button({
            label: _('Start'),
            css_classes: ['suggested-action'],
            valign: Gtk.Align.CENTER,
        });
        const stopLogButton = new Gtk.Button({
            label: _('Stop'),
            sensitive: false,
            valign: Gtk.Align.CENTER,
        });
        const clearLogButton = new Gtk.Button({
            label: _('Clear'),
            valign: Gtk.Align.CENTER,
        });

        buttonBox.append(clearLogButton);
        buttonBox.append(startLogButton);
        buttonBox.append(stopLogButton);

        const buttonGroup = new Adw.PreferencesGroup();
        logsPage.add(buttonGroup);
        buttonGroup.add(buttonBox);

        // ---- Log streaming state ----
        let _logConnection = null;
        let _logCancellable = null;
        let _logStreaming = false;

        const appendLog = (text) => {
            const iter = logBuffer.get_end_iter();
            logBuffer.insert(iter, text, -1);
            // Auto-scroll to bottom.
            const endMark = logBuffer.create_mark(null, logBuffer.get_end_iter(), false);
            logView.scroll_mark_onscreen(endMark);
            logBuffer.delete_mark(endMark);
        };

        const stopLogStream = () => {
            _logStreaming = false;
            if (_logCancellable) {
                _logCancellable.cancel();
                _logCancellable = null;
            }
            if (_logConnection) {
                try { _logConnection.close(null); } catch (_e) {}
                _logConnection = null;
            }
            startLogButton.sensitive = true;
            stopLogButton.sensitive = false;
            appendLog('[Log stream stopped]\n');
        };

        const startLogStream = () => {
            if (_logStreaming)
                return;

            // Check daemon is reachable first.
            const check = sendCommandSync('status');
            if (check === null) {
                appendLog('[Daemon not running — start recording once to launch it, then try again]\n');
                return;
            }

            _logCancellable = new Gio.Cancellable();
            try {
                const socketClient = new Gio.SocketClient({timeout: 2});
                const address = new Gio.UnixSocketAddress({path: SOCKET_PATH});
                _logConnection = socketClient.connect(address, _logCancellable);

                // Send the log-start command.
                const out = _logConnection.get_output_stream();
                out.write_all('log-start\n', _logCancellable);

                // Read the "ok\n" acknowledgement line.
                const din = new Gio.DataInputStream({
                    base_stream: _logConnection.get_input_stream(),
                });
                const [ack] = din.read_line_utf8(_logCancellable);
                if (!ack || ack.trim() !== 'ok') {
                    appendLog('[Unexpected ack from daemon — aborting]\n');
                    stopLogStream();
                    return;
                }

                // The 2s timeout was only for the handshake; log lines can be
                // minutes apart.
                _logConnection.get_socket().set_timeout(0);

                _logStreaming = true;
                startLogButton.sensitive = false;
                stopLogButton.sensitive = true;
                appendLog('[Log stream started — live output from daemon]\n');

                // Read lines asynchronously so we don't block the UI.
                const readNextLine = () => {
                    if (!_logStreaming)
                        return;
                    din.read_line_async(
                        GLib.PRIORITY_DEFAULT,
                        _logCancellable,
                        (src, res) => {
                            try {
                                const [line] = src.read_line_finish_utf8(res);
                                if (line === null) {
                                    // EOF — daemon closed connection.
                                    stopLogStream();
                                    return;
                                }
                                appendLog(line + '\n');
                                readNextLine();
                            } catch (_e) {
                                // Cancelled or error — stop cleanly.
                                if (_logStreaming)
                                    stopLogStream();
                            }
                        },
                    );
                };
                readNextLine();

            } catch (e) {
                appendLog(`[Failed to connect: ${e.message}]\n`);
                stopLogStream();
            }
        };

        startLogButton.connect('clicked', () => startLogStream());
        stopLogButton.connect('clicked', () => stopLogStream());
        clearLogButton.connect('clicked', () => logBuffer.set_text('', 0));

        // Stop streaming if the preferences window is closed.
        window.connect('close-request', () => {
            stopLogStream();
            return false;
        });

        // -----------------------------------------------------------
        // Save config.json + notify daemon whenever any relevant
        // setting changes.
        // -----------------------------------------------------------
        const keysToWatch = [
            'engine', 'model', 'input-device', 'chunk-seconds', 'vocabulary',
            'idle-timeout-never', 'idle-timeout-minutes', 'cpu-fallback',
            'color-idle', 'color-recording', 'color-loading',
        ];

        const writeConfig = () => {
            const idleTimeoutSeconds = settings.get_boolean('idle-timeout-never')
                ? 0
                : settings.get_int('idle-timeout-minutes') * 60;

            const config = {
                engine: settings.get_string('engine'),
                model: settings.get_string('model'),
                input_device: settings.get_string('input-device'),
                chunk_seconds: settings.get_double('chunk-seconds'),
                vocabulary: settings.get_string('vocabulary'),
                idle_timeout: idleTimeoutSeconds,
                cpu_fallback: settings.get_boolean('cpu-fallback'),
                color_idle: settings.get_string('color-idle'),
                color_recording: settings.get_string('color-recording'),
                color_loading: settings.get_string('color-loading'),
            };

            try {
                const dir = Gio.File.new_for_path(CONFIG_PATH).get_parent();
                if (!dir.query_exists(null))
                    dir.make_directory_with_parents(null);

                const file = Gio.File.new_for_path(CONFIG_PATH);
                const contents = JSON.stringify(config, null, 2);
                file.replace_contents(
                    contents, null, false,
                    Gio.FileCreateFlags.REPLACE_DESTINATION, null,
                );
            } catch (e) {
                logError(e, 'sayd: failed to write config.json');
            }

            // Ask the daemon to reload, if it's running. No-op if not.
            sendCommandSync('reload-config');
        };

        // Write config once on open (covers first-run with no config.json yet).
        writeConfig();

        const handlerIds = [];
        for (const key of keysToWatch)
            handlerIds.push(settings.connect(`changed::${key}`, () => writeConfig()));

        window.connect('close-request', () => {
            for (const id of handlerIds)
                settings.disconnect(id);
            return false;
        });
    }
}

/**
 * Add an Adw.ActionRow with a color-picker button bound to a string
 * GSettings key holding a "#rrggbb" hex color.
 */
function addColorRow(group, settings, key, title) {
    const row = new Adw.ActionRow({title});
    group.add(row);

    const colorButton = new Gtk.ColorButton({
        valign: Gtk.Align.CENTER,
    });

    const rgba = new Gdk.RGBA();
    if (!rgba.parse(settings.get_string(key)))
        rgba.parse('#ffffff');
    colorButton.set_rgba(rgba);

    colorButton.connect('color-set', () => {
        const c = colorButton.get_rgba();
        const toHex = v => Math.round(v * 255).toString(16).padStart(2, '0');
        const hex = `#${toHex(c.red)}${toHex(c.green)}${toHex(c.blue)}`;
        settings.set_string(key, hex);
    });

    row.add_suffix(colorButton);
    row.activatable_widget = colorButton;
}

/**
 * Send a single-line command to the daemon's control socket and return
 * the trimmed response, or null if the daemon isn't reachable.
 *
 * prefs.js runs in a separate process from the Shell, so this uses a
 * short-lived synchronous GLib socket connection just like the main
 * extension does.
 */
function sendCommandSync(command) {
    let connection = null;
    try {
        const socketClient = new Gio.SocketClient({timeout: 2});
        const address = new Gio.UnixSocketAddress({path: SOCKET_PATH});
        connection = socketClient.connect(address, null);

        const outStream = connection.get_output_stream();
        const inStream = connection.get_input_stream();

        outStream.write_all(command + '\n', null);

        const dataInStream = new Gio.DataInputStream({base_stream: inStream});
        const [line] = dataInStream.read_line_utf8(null);

        connection.close(null);
        return line ? line.trim() : null;
    } catch (e) {
        if (connection) {
            try {
                connection.close(null);
            } catch (_e) { /* ignore */ }
        }
        return null;
    }
}
