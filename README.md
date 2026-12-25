# glance

[![CI](https://github.com/Greenstorm5417/glance/actions/workflows/ci.yml/badge.svg)](https://github.com/Greenstorm5417/glance/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A small Wayland daemon that locks the screen when the camera sees somebody who is not you using
the computer. It works with any screen locker and never unlocks anything: that always takes your
password.

- **Small:** about 1.5 MB while waiting and 3 to 4 MB during a check, with everything kept loaded.
- **Idle when you are:** it checks only while there is input, and sees that there was input,
  never which keys.
- **Private:** pictures never reach the disk or the network, and are wiped from memory once they
  have been turned into numbers. See [Privacy](#privacy).
- **Adapts:** it learns new looks without letting a stranger train it.

## Requirements

- Linux on x86-64
- A Wayland compositor with `ext-idle-notify-v1` version 2, such as current wlroots compositors
- A V4L2 camera with 640x360 `GREY` or `YUYV` video; an infrared camera works best
- To build: Rust 1.90 or newer with the `x86_64-unknown-linux-musl` target, `curl`, and Python 3
  with `numpy` and `onnx` to convert the networks

It has been developed on one laptop with an infrared camera. Reports from other hardware are
welcome.

## Install

```sh
git clone https://github.com/Greenstorm5417/glance.git
cd glance
rustup target add x86_64-unknown-linux-musl
scripts/install.sh          # program and networks, no root
```

Copy [`glance.conf.example`](glance.conf.example) to `~/.config/glance/config` and set your camera
and locker. Then:

```sh
glance enroll               # teach it your face, about a minute
glance test                 # live scores, never locks
glance daemon --dry-run     # logs "would lock" instead of locking
```

Use the dry run for a while. When it never says "would lock" about you, install a service:

```sh
scripts/install.sh --systemd        # systemd user service
scripts/install.sh --runit DIR      # runit, DIR being your session's service directory
```

The systemd service needs a session that starts `graphical-session.target` and passes
`WAYLAND_DISPLAY` to systemd. It has not been tested yet; the runit service has.

## Configuration

| Key | Default | Meaning |
|---|---|---|
| `camera` | `/dev/video2` | Camera device |
| `interval` | `1` | Pause between checks in seconds, while there is input |
| `threshold` | `0.42` | Score needed to count as you |
| `min_face` | `28` | Smallest distance between the eyes, in pixels, to judge a face |
| `lock_on_no_face` | `off` | Also lock after 5 seconds of input without a clear face |
| `learn` | `on` | Learn new looks |
| `lock_command` | `swaylock` | Command that locks the screen, with arguments |
| `locker_process` | name of the command | Process name of the locker |

### Using your own locker

glance looks for a process named `locker_process` to know whether the screen is locked. Set it when
`lock_command` is a script that starts something else. The locker should exit with status 0 only
after a successful unlock: glance then learns how you look now. After any other status it starts the
locker again.

## How it works

1. The daemon sleeps until the compositor reports input, then checks, pausing for the interval
   between checks. The camera is open only during a check.
2. The check takes pictures with the infrared light on and off and subtracts them, finds faces with
   YuNet and compares them with your templates using SFace.
3. It locks only after three clear pictures of a stranger with nobody in view who matches you. You
   plus others stays unlocked. Scores just below the threshold count for neither side.

The networks run in a small built-in engine that evaluates a few rows at a time, with 8-bit weights
mapped from disk and dropped layer by layer.

### Learning

- A new look that clearly matches your *enrolled* pictures is added, at most one per half hour.
  Learned looks never vouch for others, so nobody can drift the templates towards their own face.
- If you changed so much that it locks you out, unlocking with your password teaches it the new look,
  provided you are alone in view and still resemble yourself somewhat.
- It keeps at most 12 learned looks. Run `glance enroll` to start over.

This follows [Biometric Backdoors](https://arxiv.org/abs/1905.09162) on template poisoning and
[arXiv:1911.12688](https://arxiv.org/abs/1911.12688) on updating templates.

## Privacy

Pictures are handled only by a separate process, which gives up these rights before it opens the
camera. The kernel enforces this, and the process cannot undo it:

- **No network:** it cannot create a socket of any kind or start another program (seccomp).
- **No pictures on disk:** it can write files only in `~/.local/share/glance` (Landlock, Linux 5.13 or
  newer), and the only thing the code writes there is `owner.bin`, which holds numbers. Its memory
  is kept out of swap and core dumps.
- **No pictures kept:** each picture is wiped before the next one is taken, a face crop at the latest
  when the check ends, and the camera buffers when the camera closes.

The daemon itself never sees a picture, only "owner", "stranger" or "no face". It has no network code
and talks only to the compositor, but it is not sandboxed, because the screen locker it starts would
inherit the restrictions and could no longer check your password. Only `scripts/fetch-models.sh`, which
the installer runs, downloads anything.

## Limits

glance is an extra on top of your password, not a replacement for it.

- No visible face means no lock. Covering the camera or staying out of view gets around it unless
  `lock_on_no_face` is on.
- Recognition is not perfect. A close relative or a mask may pass, and photos have not been tested.
- Only numbers derived from pictures are stored, in `~/.local/share/glance/owner.bin`, readable only
  by you. They are still biometric data, so do not share the file.
- Killing glance during a check can leave the infrared setting of the camera changed until the next
  check.

## Uninstall

Remove the service (`systemctl --user disable --now glance`, or `sv down DIR/glance` and delete
`DIR/glance`), then `~/.local/bin/glance`, `~/.local/share/glance` and `~/.config/glance`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE). The networks are downloaded from the
[OpenCV Zoo](https://github.com/opencv/opencv_zoo) and are not part of this repository: YuNet is MIT
and SFace is Apache 2.0.
