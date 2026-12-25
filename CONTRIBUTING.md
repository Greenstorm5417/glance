# Contributing

Bug reports and pull requests are welcome. For a wrong lock or a missed stranger, include the
log lines with the scores and the camera model. Never attach `owner.bin` or pictures of faces.

## Checks

CI runs these on every pull request; please run them first:

```sh
cargo fmt --check
cargo clippy --release --all-targets --locked -- -D warnings
cargo test --release --locked
ruff check && ruff format --check
shellcheck scripts/*.sh service/runit/run service/runit/finish service/runit/log/run
```

The build needs the static target: `rustup target add x86_64-unknown-linux-musl`.

`scripts/blaze-test.sh` is optional and needs the blaze Rust compiler with
linear types in `~/.blaze/bin` (or set `BLAZE`); the `blaze` crate on crates.io is unrelated. It treats `Camera`, `Frame` and `Emitter` as linear types, so
losing one on any path is a compile error. It is not part of CI.

## Guidelines

- Memory is the main constraint: measure peak use before and after changes to `src/nn.rs`,
  `src/face.rs` or `src/camera.rs`.
- The daemon must not wake up or open the camera without input, and must close the camera between
  checks.
- Pictures stay in the sandboxed process: never write, log or send them, and drop them as soon as
  they are numbers. No network code.
- Every `unsafe` block needs a `SAFETY` comment.
- Add user-visible changes to `CHANGELOG.md`.
