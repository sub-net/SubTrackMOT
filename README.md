# SubTrackMOT

Embedded-safe `#![no_std]` multi-object tracking (MOT) library in pure Rust with native rectangular Jonker-Volgenant linear assignment, ByteTrack, OC-SORT virtual trajectories, ByteTraX unified thresholding, and MR2-ByteTrack confidence rescoring.

## Features

- **Zero-alloc fixed-capacity mode:** `FixedTracker<MAX_TRACKS, MAX_DETS>` and `JvWorkspace<MAX_M, MAX_N>` compile under strict `#![no_std]` without `alloc` for microcontrollers, ARMv7 edge nodes, bare-metal kernels, and WASM.
- **Native rectangular JV solver (`f64`):** Solves `m x n` assignment with uniform unmatched `reject_cost` via implicit rejection and zero square matrix expansion.
- **Cost kernels:** `IoU`, `GIoU`, `DIoU`, and 3D Mahalanobis squared distance (`3x3` Cholesky inverse). The 2D tracker rejects `Mahalanobis3d`. Use `compute_cost_matrix_mahalanobis_3d` with `Box3D` inputs.
- **`bench --json`:** prints `jv_64x64_us` and `tracker_50obj_fps`. The 50-object path runs real Jonker-Volgenant assignment. Extra keys cover rectangular JV, 32/33-object frames, OC-SORT gaps, a wide cost matrix, and CRC32C.
- **SIMD (`simd` feature):** runtime AVX-512/AVX2/SSE on `x86_64` with `std`, compile-time features on `no_std`, NEON, and WASM `simd128`. Scalar fallbacks stay bit-exact.
- **Trackers:** `ByteTrack`, `OC-SORT` (observation-centric virtual trajectory smoothing), `ByteTraX` (unified threshold + stringent initiation), and `MR2-ByteTrack` (probability union rescoring across full/low-resolution frames).
- **Wire format (`STM1`):** 48-byte little-endian header, 28/48-byte detection/track records (+28 B 3D extension), and CRC32C header/trailer integrity.

## Workspace Crates

- `crates/sub-trackmot-core`: `#![no_std]` core tracker and JV solver (`#![forbid(unsafe_code)]` default, optional `alloc`, `std`, `simd`).
- `crates/sub-trackmot-cli`: `sub-trackmot` CLI (`track`, `eval`, `info`, `verify`, `bench`).
- `crates/sub-trackmot-ffi`: C99 FFI (`libsub_trackmot.so.0`, `sub_trackmot.h`, `sub-trackmot.pc`).
- `crates/sub-trackmot-wasm`: `wasm-bindgen` bindings for `wasm32-unknown-unknown`.

## Build and Test

```sh
cargo test --locked --no-default-features -p sub-trackmot-core
cargo test --locked --workspace
cargo check --locked --no-default-features -p sub-trackmot-core --target x86_64-unknown-none
cargo check --locked -p sub-trackmot-wasm --target wasm32-unknown-unknown
```

## License

Source-available under the MIT + No Capture License (`MITNC-1.1`, `SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See [LICENSE](LICENSE).
