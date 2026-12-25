# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Daemon that checks the camera only while there is input and locks when it sees a stranger.
- Guided enrolment, live scores and a dry-run mode.
- Learning of new looks, guarded against drifting towards another person.
- Support for any screen locker through `lock_command` and `locker_process`.
- runit and systemd user services.
- Pictures are handled in a sandboxed process without network access, are never written to disk or
  swap, and are wiped from memory after use.
