#!/bin/sh
# Test with blaze, in independent parts that run at the same time:
# - the unit tests;
# - a check with camera frames, the emitter and the camera itself as linear types, where
#   losing one on any path is a compile error;
# - three copies broken on purpose, to prove that such mistakes really are caught.
#
# The tests run without the linear attributes: in blaze 0.20261222.2, one linear type
# anywhere in a crate makes unrelated `iter.collect()` calls return empty Vecs at run time.
# Checking is not affected, and neither is the real binary, which cargo builds.
#
# The sandbox test is left to `cargo test`: blaze confines the tests it runs, and glance
# cannot set up its own sandbox inside that one.
set -eu
cd "$(dirname "$0")/.."
blaze=${BLAZE:-$HOME/.blaze/bin/blaze}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/plain"
cp -r Cargo.toml Cargo.lock src "$tmp/plain/"
cp -r "$tmp/plain" "$tmp/good"
# blaze has no feature flag, so the copy gets `linear` as its default feature.
sed -i 's/^linear = \[\]/default = ["linear"]\nlinear = []/' "$tmp/good/Cargo.toml"
for d in frame emitter camera; do cp -r "$tmp/good" "$tmp/$d"; done
sed -i 's/cfg_attr(miri, ignore = "Miri has no seccomp")/ignore = "confined by blaze"/' \
    "$tmp/plain/src/sandbox.rs"

# Lose a frame when the second capture fails; forget the emitter; forget the camera.
sed -i '/Err(e) => {/{n;s/self.give_back(a)?;/let _ = \&a;/}' "$tmp/frame/src/camera.rs"
sed -i 's/e.restore(file);/let _ = \&e;/' "$tmp/emitter/src/camera.rs"
sed -i '0,/    cam.close();/s//    let _ = \&cam;/' "$tmp/camera/src/vision.rs"

run() { # name, command: keep the output and the exit status
    name=$1; shift
    if "$@" >"$tmp/$name.log" 2>&1; then echo 0; else echo $?; fi >"$tmp/$name.status"
}
run plain "$blaze" test "$tmp/plain" &
for d in good frame emitter camera; do run $d "$blaze" check "$tmp/$d" & done
wait

fail=0
bad() { echo "FAIL: $1"; tail -n 30 "$tmp/$2.log"; fail=1; }
if [ "$(cat "$tmp/plain.status")" = 0 ]; then
    grep 'test result' "$tmp/plain.log"
else
    bad "unit tests" plain
fi
if [ "$(cat "$tmp/good.status")" = 0 ]; then
    echo "ok: no camera resource can be lost"
else
    bad "linear check" good
fi
for d in frame emitter camera; do
    if diff -rq "$tmp/good/src" "$tmp/$d/src" >/dev/null; then
        echo "FAIL: the $d mutation no longer applies"; fail=1
    elif [ "$(cat "$tmp/$d.status")" = 0 ]; then
        echo "FAIL: blaze accepted a lost $d"; fail=1
    elif grep -q 'must be used up' "$tmp/$d.log"; then
        echo "ok: a lost $d is refused"
    else
        bad "$d was refused for another reason" $d
    fi
done
exit $fail
