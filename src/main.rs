mod address;
mod ec;
mod field;
#[cfg(has_cuda)]
mod gpu;
mod pattern;
mod scanner;

use crossbeam_channel::bounded;
use pattern::Pattern;
use scanner::{scan_thread, Hit};
use std::{
    fs::OpenOptions,
    io::{self, BufWriter, Write},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

struct Config {
    min_repeat:  Option<usize>,
    suffix:      Option<String>,
    prefix:      Option<String>,
    ignore_case: bool,
    threads:     Option<usize>,
    out_file:    String,
    limit:       u64,
    gpu:         bool,
    gpu_device:  i32,
    gpu_threads: usize,
}

fn parse_args() -> Config {
    let mut cfg = Config {
        min_repeat:  None,
        suffix:      None,
        prefix:      None,
        ignore_case: false,
        threads:     None,
        out_file:    "hits.csv".to_string(),
        limit:       0,
        gpu:         false,
        gpu_device:  0,
        gpu_threads: 32768,
    };

    let mut args = std::env::args().skip(1).peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--min-repeat" => {
                cfg.min_repeat = Some(args.next()
                    .expect("--min-repeat needs a value")
                    .parse()
                    .expect("--min-repeat must be a non-negative integer"));
            }
            "--suffix" => {
                cfg.suffix = Some(
                    args.next().expect("--suffix needs a value")
                );
            }
            "--prefix" => {
                cfg.prefix = Some(
                    args.next().expect("--prefix needs a value")
                );
            }
            "--ignore-case" | "-i" => cfg.ignore_case = true,
            "--threads" => {
                cfg.threads = Some(args.next()
                    .expect("--threads needs a value")
                    .parse()
                    .expect("--threads must be a non-negative integer"));
            }
            "--out" => {
                cfg.out_file = args.next().expect("--out needs a value");
            }
            "--limit" => {
                cfg.limit = args.next()
                    .expect("--limit needs a value")
                    .parse()
                    .expect("--limit must be a non-negative integer");
            }
            "--gpu" => cfg.gpu = true,
            "--gpu-device" => {
                cfg.gpu_device = args.next()
                    .expect("--gpu-device needs a value")
                    .parse()
                    .expect("--gpu-device must be an integer");
            }
            "--gpu-threads" => {
                cfg.gpu_threads = args.next()
                    .expect("--gpu-threads needs a value")
                    .parse()
                    .expect("--gpu-threads must be a positive integer");
            }
            "--help" | "-h" => print_help(0),
            other => {
                eprintln!("Unknown argument: {other}");
                print_help(2);
            }
        }
    }

    cfg
}

fn print_help(code: i32) -> ! {
    eprintln!(
        "\
TRON Vanity Address Generator  (incremental EC + Base58-mod filter)

USAGE
  vanity [OPTIONS]

OPTIONS
  --min-repeat N   Minimum trailing repeated-digit run length
                   (default: 4, or 0 = off when --suffix/--prefix is given)
  --suffix STR     Require address to end with this Base58 string (e.g. 7777, Abc)
  --prefix STR     Require address to start with this Base58 string, 'T' included
                   (e.g. TRoN, TXyz; 2nd char is one of 9A-HJ-NP-Z)
  -i, --ignore-case
                   Letters of --prefix/--suffix match in either case
                   (TAnonymous also finds TAnOnYmoUs; ×2 faster per such letter)
  --threads N      CPU worker threads  (default: logical CPU count; 0 with --gpu)
  --gpu            Search on the CUDA GPU
  --gpu-device N   CUDA device index  (default: 0)
  --gpu-threads N  GPU threads, each with its own random start  (default: 32768)
  --out FILE       Append hits to this CSV file  (default: hits.csv)
  --limit N        Stop after N hits  (0 = run forever, default: 0)
  --help           Show this message

EXAMPLES
  # Any address ending with 4+ same digits
  vanity --min-repeat 4

  # Exactly '77777' suffix, stop after 1 hit
  vanity --suffix 77777 --limit 1

  # 6+ repeated digit, 32 threads
  vanity --min-repeat 6 --threads 32

  # 7+ repeated digit on the GPU
  vanity --gpu --min-repeat 7

  # 'TAnonymous' in any mix of upper/lower case
  vanity --gpu --prefix TAnonymous --ignore-case --limit 1

  # Starts with 'TRoN', ends with '777', on the GPU
  vanity --gpu --prefix TRoN --suffix 777 --limit 1
"
    );
    std::process::exit(code);
}

fn main() {
    let cfg = parse_args();

    let min_repeat = cfg.min_repeat
        .unwrap_or(if cfg.suffix.is_some() || cfg.prefix.is_some() { 0 } else { 4 });
    let threads = cfg.threads.unwrap_or(if cfg.gpu { 0 } else { num_cpus::get() });
    let pattern = match Pattern::new(min_repeat, cfg.suffix.as_deref(), cfg.prefix.as_deref(), cfg.ignore_case) {
        Ok(p) => Arc::new(p),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    #[cfg(not(has_cuda))]
    if cfg.gpu {
        eprintln!("this build has no CUDA backend (nvcc was not found at build time)");
        std::process::exit(1);
    }

    eprintln!(
        "vanity  cpu_threads={}  gpu={}  min_repeat={}  prefix={:?}  suffix={:?}  ignore_case={}  out={}  limit={}",
        threads, cfg.gpu, min_repeat, cfg.prefix, cfg.suffix, cfg.ignore_case, cfg.out_file, cfg.limit
    );

    let stop       = Arc::new(AtomicBool::new(false));
    let counter    = Arc::new(AtomicU64::new(0));
    let hits_total = Arc::new(AtomicU64::new(0));

    let (tx, rx) = bounded::<Hit>(512);

    let out_path      = cfg.out_file.clone();
    let hits_total_w  = Arc::clone(&hits_total);
    let stop_w        = Arc::clone(&stop);
    let limit         = cfg.limit;

    let writer = thread::Builder::new()
        .name("writer".into())
        .spawn(move || {
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&out_path)
                .expect("cannot open output file");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = file.set_permissions(std::fs::Permissions::from_mode(0o600));
            }
            let is_empty = file.metadata().map(|m| m.len() == 0).unwrap_or(true);
            let mut w = BufWriter::new(file);

            if is_empty {
                let _ = writeln!(w, "address_base58,address_hex,private_key_hex,digit,run_len");
            }

            while let Ok(hit) = rx.recv() {
                if limit != 0 && hits_total_w.load(Ordering::Relaxed) >= limit {
                    continue;
                }
                println!(
                    "HIT  {}  {}x{}  priv={}",
                    hit.address_b58, hit.digit, hit.run_len, hit.privkey_hex
                );
                let _ = io::stdout().flush();

                let _ = writeln!(
                    w,
                    "{},{},{},{},{}",
                    hit.address_b58,
                    hit.address_hex,
                    hit.privkey_hex,
                    hit.digit,
                    hit.run_len,
                );
                let _ = w.flush();

                let n = hits_total_w.fetch_add(1, Ordering::Relaxed) + 1;
                if limit != 0 && n >= limit {
                    stop_w.store(true, Ordering::Relaxed);
                }
            }

            let _ = w.flush();
        })
        .expect("failed to spawn writer thread");

    let stop_s   = Arc::clone(&stop);
    let counter_s = Arc::clone(&counter);
    let hits_s   = Arc::clone(&hits_total);

    let stats = thread::Builder::new()
        .name("stats".into())
        .spawn(move || {
            let start = Instant::now();
            let mut prev_keys: u64 = 0;

            while !stop_s.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_secs(1));

                let total = counter_s.load(Ordering::Relaxed);
                let found = hits_s.load(Ordering::Relaxed);
                let rate  = total.saturating_sub(prev_keys);
                prev_keys = total;

                eprintln!(
                    "[{:5}s]  keys={:<14}  {:>10}/s  hits={}",
                    start.elapsed().as_secs(),
                    total,
                    rate,
                    found,
                );
            }
        })
        .expect("failed to spawn stats thread");

    let mut workers = Vec::with_capacity(threads + 1);

    #[cfg(has_cuda)]
    if cfg.gpu {
        let gcfg = gpu::GpuConfig { device: cfg.gpu_device, threads: cfg.gpu_threads };
        let pattern = Arc::clone(&pattern);
        let stop    = Arc::clone(&stop);
        let counter = Arc::clone(&counter);
        let tx      = tx.clone();
        workers.push(
            thread::Builder::new()
                .name("gpu".into())
                .spawn(move || {
                    if let Err(e) = gpu::run_gpu(gcfg, pattern, Arc::clone(&stop), counter, tx) {
                        eprintln!("gpu error: {e}");
                        stop.store(true, Ordering::Relaxed);
                    }
                })
                .expect("failed to spawn gpu thread"),
        );
    }

    for id in 0..threads {
        let pattern = Arc::clone(&pattern);
        let stop    = Arc::clone(&stop);
        let counter = Arc::clone(&counter);
        let tx      = tx.clone();

        workers.push(
            thread::Builder::new()
                .name(format!("worker-{id}"))
                .spawn(move || scan_thread(pattern, stop, counter, tx))
                .expect("failed to spawn worker thread"),
        );
    }

    drop(tx);

    for w in workers {
        let _ = w.join();
    }

    stop.store(true, Ordering::Relaxed);

    let _ = stats.join();
    let _ = writer.join();

    eprintln!(
        "\ndone  total_keys={}  hits={}",
        counter.load(Ordering::Relaxed),
        hits_total.load(Ordering::Relaxed),
    );
}
