#!/bin/sh
# Install the program and networks for this user. Needs no root.
#   scripts/install.sh                 program and networks
#   scripts/install.sh --runit DIR     also a runit service in DIR, a directory that a
#                                      runsvdir started inside your session watches
#   scripts/install.sh --systemd       also a systemd user service
set -eu

usage() {
    echo "usage: scripts/install.sh [--runit DIR | --systemd]" >&2
    exit 64
}
mode=${1:-}
case $mode in
'') [ $# = 0 ] || usage ;;
--systemd) [ $# = 1 ] || usage ;;
--runit)
    [ $# = 2 ] || usage
    [ -d "$2" ] || { echo "$2 is not a directory" >&2; exit 1; }
    services=$(cd "$2" && pwd)
    ;;
*) usage ;;
esac

cd "$(dirname "$0")/.."
bin=$HOME/.local/bin
data=${XDG_DATA_HOME:-$HOME/.local/share}/glance
cargo build --release --locked
if ! [ -f models/sface.flm ] || ! [ -f models/yunet.flm ]; then
    scripts/fetch-models.sh
fi
mkdir -p "$bin" "$data"
# Rename into place: a running daemon keeps its old file.
install -m 755 target/x86_64-unknown-linux-musl/release/glance "$bin/.glance.new"
mv "$bin/.glance.new" "$bin/glance"
for m in yunet sface; do
    install -m 644 "models/$m.flm" "$data/.$m.new"
    mv "$data/.$m.new" "$data/$m.flm"
done
echo "installed $bin/glance"

[ -n "$mode" ] || exit 0
[ -f "$data/owner.bin" ] || { echo "run 'glance enroll' first" >&2; exit 1; }
case $mode in
--runit)
    [ ! -e "$services/glance" ] || { echo "service already installed"; exit 0; }
    # Hidden until complete, so that runsvdir never sees half a service.
    new=$(mktemp -d "$services/.glance.XXXXXX")
    chmod 755 "$new"
    cp -r service/runit/. "$new/"
    mv "$new" "$services/glance"
    ;;
--systemd)
    units=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
    mkdir -p "$units"
    install -m 644 service/systemd/glance.service "$units/glance.service"
    systemctl --user daemon-reload
    systemctl --user enable --now glance.service
    ;;
esac
echo "service installed"
