# tron-vanity

Fast TRON vanity address generator written in Rust, with an optional CUDA backend.

It finds addresses that:

- start with a chosen string: `TBoss…`, `TCrypto…`
- end with a chosen string: `…777`, `…2026`
- end with a run of one repeated digit: `…44444`
- match any combination of the above, optionally **case-insensitive** (`TAnOnYmoUs`)

Before a hit is printed, the CPU re-derives it from its private key with
libsecp256k1. A bug in the fast paths can therefore only lose hits. It can never
produce a wrong key.

---

## Benchmarks

Measured on a laptop with an Intel Core i5-12450HX (8 cores, 12 threads) and an
NVIDIA GeForce RTX 2050 Laptop GPU (4 GB). Debian 13, Linux 6.12, power profile
`balanced`, release build. Each run lasted 60 s; throughput is averaged from
second 10 to second 60, so start-up time is excluded.

| Implementation | Pattern | Throughput | vs. naive |
|---|---|---:|---:|
| Naive: libsecp256k1 `k·G` + full encoding per key, 12 threads | any | 0.19 M keys/s | 1× |
| **CPU**, 12 threads | suffix | 6.6 M keys/s | 34× |
| **CPU**, 12 threads | prefix | 8.3 M keys/s | 43× |
| **GPU**, RTX 2050 Laptop | suffix / repeated digits | 224 M keys/s | 1 150× |
| **GPU**, RTX 2050 Laptop | prefix | 335 M keys/s | 1 720× |
| **GPU**, RTX 2050 Laptop | prefix, case-insensitive (64 spellings) | 329 M keys/s | 1 690× |

A prefix is cheaper to check than a suffix. A prefix depends only on the keccak
output, so a candidate that does not match is dropped before either SHA-256 round
of the checksum ([How it works](#how-it-works)).

### Expected search time

The table below estimates the average time per hit on the RTX 2050 Laptop at the
throughput measured above. The search has no memory, so stopping and restarting
loses nothing.

| Command | Keys per hit (avg.) | Time per hit (avg.) |
|---|---:|---:|
| `--prefix TBoss` | 4.9 · 10⁶ | instant |
| `--suffix 77777` | 6.6 · 10⁸ | ~3 s |
| `--prefix TCrypto` | 1.6 · 10¹⁰ | ~50 s |
| `--min-repeat 7` | 2.4 · 10¹¹ | ~18 min |
| `--prefix TBoss --suffix 777` | 9.5 · 10¹¹ | ~47 min |
| `--suffix 7777777` | 2.2 · 10¹² | ~2.7 h |
| `-i --prefix TAnonymous` | 5.0 · 10¹³ | ~1.7 days |
| `--prefix TAnonymous` | 3.2 · 10¹⁵ | ~3.7 months |

How to estimate the cost of a pattern:

- the leading `T` is free;
- the second character has ~25 possible values;
- every other prefix or suffix character has 58;
- with `-i`, the cost halves for every letter that exists in both cases;
- `--min-repeat N` costs about `58^N / 9` keys.

---

## Build

```bash
cargo build --release        # → target/release/vanity
```

When `nvcc` is on `PATH`, the build includes the CUDA backend automatically.
Without it you get a CPU-only binary, and `--gpu` says so.

| Variable | Effect |
|---|---|
| `VANITY_NO_CUDA=1` | skip the GPU backend |
| `NVCC=/path/to/nvcc` | nvcc used for detection |
| `CUDA_ARCH=sm_86` | target architecture (default: `native`, the GPU in this machine) |
| `CUDAHOSTCXX=g++-13` | host compiler for nvcc, if the system `c++` is too new for it |

`.cargo/config.toml` sets `target-cpu=x86-64-v3` (AVX2/BMI2). On some Intel hybrid
CPUs, `target-cpu=native` makes `sha2` much slower.

```bash
cargo test --release         # pattern-matching tests
```

---

## Usage

```bash
# Starts with TBoss and ends with 666, on the GPU; stop after the first hit
vanity --gpu --prefix TBoss --suffix 666 --limit 1

# "TAnonymous" in any mix of upper and lower case
vanity --gpu -i --prefix TAnonymous --limit 1

# 7 or more identical trailing digits
vanity --gpu --min-repeat 7

# Exact suffix on the CPU, 16 threads
vanity --suffix 77777 --threads 16
```

| Option | Meaning |
|---|---|
| `--prefix STR` | address starts with `STR`, including the leading `T` |
| `--suffix STR` | address ends with `STR` (up to 10 characters) |
| `--min-repeat N` | at least `N` identical trailing digits (default 4; off when `--prefix` or `--suffix` is given) |
| `-i`, `--ignore-case` | letters of `--prefix` / `--suffix` match in either case |
| `--gpu` | search on the CUDA GPU |
| `--gpu-device N` | CUDA device index (default 0) |
| `--gpu-threads N` | GPU threads, each with its own random start (default 32768) |
| `--threads N` | CPU worker threads (default: all logical CPUs; 0 with `--gpu`) |
| `--limit N` | stop after `N` hits (default 0: run until stopped) |
| `--out FILE` | append hits to this CSV file (default `hits.csv`) |

### Which patterns are possible

- Base58 has no `0`, `O`, `I` or `l`. With `-i`, `O` and `l` are accepted and
  matched as `o` and `L`.
- Every TRON address starts with `T`.
- The second character is always one of `9ABCDEFGHJKLMNPQRSTUVWXYZ`. After `T9`
  and `TZ`, only some continuations exist. An impossible prefix is rejected with
  an explanation.

### Output

Each hit is printed and appended to the CSV file:

```text
address_base58,address_hex,private_key_hex,digit,run_len
```

The file is created with mode `0600` and flushed after every hit.

---

## How it works

```text
private key k → P = k·G → keccak256(P.x ‖ P.y)[12..] → raw = 0x41 ‖ addr   (21 bytes)
              → checksum = sha256(sha256(raw))[0..4] → Base58(raw ‖ checksum)
```

### CPU (`src/scanner.rs`, `src/ec.rs`, `src/field.rs`)

- Walks the curve incrementally (`P ← P + G`) instead of doing one scalar
  multiplication per key.
- Uses Jacobian coordinates and normalizes 64 points at a time with Montgomery
  batch inversion, so each batch needs only one field inversion.
- Implements its own secp256k1 field arithmetic: 4 × u64 limbs with fast
  reduction modulo `p = 2²⁵⁶ − 2³² − 977`.

### GPU (`cuda/vanity.cu`, host side in `src/gpu.rs`)

- Each thread holds an affine center `C` and computes `C ± i·G` for
  `i = 1..255`. All these affine additions share one batched inversion.
- Each point gives **6 addresses** for 2 extra field multiplications, using the
  secp256k1 endomorphism and negation: `(x, ±y)`, `(βx, ±y)`, `(β²x, ±y)`.
- The GPU never sees a private key. It reports
  `(thread, group, offset, variant)`. The host rebuilds the key, re-derives the
  address with libsecp256k1, and reseeds that thread with a fresh random key.
- At startup, a self-test launch checks the hit rates and the CPU verification
  for every pattern type in use. If anything is off, the program refuses to run.

### Pattern filters (`src/pattern.rs`)

- **Suffix / repeated digits:** the last `K` Base58 characters equal
  `payload mod 58^K`, so they are checked without full Base58 encoding. On the
  GPU this is digit-by-digit division with early exit.
- **Prefix:** an address starts with a given string of length `L` exactly when
  its payload lies in `[v·58^(34−L), (v+1)·58^(34−L))`. That interval maps to a
  range of the 20-byte keccak output, which is checked before the checksum is
  computed. With `-i`, each spelling is one range, and the GPU binary-searches
  the sorted list of ranges.
- Every candidate passes a final exact string comparison before it is reported.

---

## Security

- Private keys come from the OS random number generator (`OsRng`). Keys of
  different hits are never neighbours on the curve walk.
- Run the program on a machine you trust. Never share the output or the CSV
  file. After importing a key into a wallet, delete the file with
  `shred -u hits.csv`.
- A vanity address is exactly as secure as any other address. But scammers
  generate look-alikes of the first and last characters for *address
  poisoning*. Always compare the **whole** address before sending funds.

This tool is for generating vanity addresses for yourself. Do not use it to
imitate other people's addresses.

---

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or
[MIT](LICENSE-MIT), at your option.
