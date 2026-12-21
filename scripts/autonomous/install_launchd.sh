#!/bin/sh
# Explicit macOS-only installation. Rendering performs no launchctl operation.
set -eu
if [ "$(uname -s)" != Darwin ]; then
    echo "launchd is available on macOS; use the portable scheduler CLI on this OS." >&2
    exit 1
fi
label=org.rustorch.autonomous
domain="gui/$(id -u)"
destination="$HOME/Library/LaunchAgents/$label.plist"
case "${1:-}" in
    render)
        [ "$#" -eq 4 ] || { echo "Usage: $0 render PYTHON CONFIG OUTPUT" >&2; exit 2; }
        "$2" -m scripts.autonomous.bootstrap --config "$3" render-launchd --output "$4"
        ;;
    install)
        [ "$#" -eq 3 ] && [ "$2" = "--activate" ] || { echo "Usage: $0 install --activate RENDERED_PLIST" >&2; exit 2; }
        /usr/bin/plutil -lint "$3"
        [ "$(/usr/libexec/PlistBuddy -c 'Print :Label' "$3")" = "$label" ]
        mkdir -p "$HOME/Library/LaunchAgents"
        [ ! -e "$destination" ] || { echo "Existing service definition; stop and review before replacing." >&2; exit 1; }
        install -m 600 "$3" "$destination"
        launchctl bootstrap "$domain" "$destination"
        ;;
    status) launchctl print "$domain/$label" ;;
    start) launchctl kickstart "$domain/$label" ;;
    stop) launchctl bootout "$domain/$label" ;;
    uninstall)
        [ -f "$destination" ] && [ "$(/usr/libexec/PlistBuddy -c 'Print :Label' "$destination")" = "$label" ]
        if launchctl print "$domain/$label" >/dev/null 2>&1; then
            launchctl bootout "$domain/$label"
        fi
        rm "$destination"
        ;;
    *) echo "Usage: $0 {render|install --activate|status|start|stop|uninstall}" >&2; exit 2 ;;
esac
