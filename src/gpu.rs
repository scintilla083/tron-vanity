use crate::address::{encode_base58, payload_hex_addr, pubkey_to_payload};
use crate::field::Fe;
use crate::pattern::Pattern;
use crate::scanner::Hit;
use crossbeam_channel::Sender;
use rand::rngs::OsRng;
use secp256k1::{PublicKey, Scalar, Secp256k1, SecretKey};
use std::os::raw::{c_char, c_int};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

extern "C" {
    fn vg_last_error() -> *const c_char;
    fn vg_group_size() -> c_int;
    fn vg_ninv() -> c_int;
    fn vg_init(
        device: c_int, nthreads: c_int, maxhits: u32, tab: *const u32,
        beta: *const u32, beta2: *const u32, name: *mut c_char, name_len: c_int,
    ) -> c_int;
    fn vg_set_pattern(sfx: *const u8, alt: *const u8, sfx_len: c_int, rep: c_int) -> c_int;
    fn vg_set_prefix(ranges: *const u32, n: c_int) -> c_int;
    fn vg_set_points(pts: *const u32, first: c_int, count: c_int) -> c_int;
    fn vg_run(groups: c_int, hits_out: *mut u32, nhits_out: *mut u32) -> c_int;
}

const MAX_HITS: usize = 1 << 16;
const TARGET_LAUNCH: Duration = Duration::from_millis(300);

const BETA: [u8; 32] = hex32("7ae96a2b657c07106e64479eac3434e99cf0497512f58995c1396c28719501ee");
const LAMBDA: [u8; 32] = hex32("5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72");

pub struct GpuConfig {
    pub device:  i32,
    pub threads: usize,
}

fn check(rc: c_int, what: &str) -> Result<(), String> {
    if rc == 0 {
        return Ok(());
    }
    let msg = unsafe { std::ffi::CStr::from_ptr(vg_last_error()) };
    Err(format!("{what}: {}", msg.to_string_lossy()))
}

const fn hex32(s: &str) -> [u8; 32] {
    let b = s.as_bytes();
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = (nib(b[2 * i]) << 4) | nib(b[2 * i + 1]);
        i += 1;
    }
    out
}

const fn nib(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("bad hex"),
    }
}

fn limbs(be: &[u8]) -> [u32; 8] {
    let mut l = [0u32; 8];
    for (i, limb) in l.iter_mut().enumerate() {
        let o = 28 - 4 * i;
        *limb = u32::from_be_bytes(be[o..o + 4].try_into().unwrap());
    }
    l
}

fn point_limbs(pk: &PublicKey, out: &mut [u32]) {
    let raw = pk.serialize_uncompressed();
    out[..8].copy_from_slice(&limbs(&raw[1..33]));
    out[8..16].copy_from_slice(&limbs(&raw[33..65]));
}

fn scalar_u64(v: u64) -> Scalar {
    let mut b = [0u8; 32];
    b[24..].copy_from_slice(&v.to_be_bytes());
    Scalar::from_be_bytes(b).unwrap()
}

fn add_signed(key: SecretKey, off: i64) -> Option<SecretKey> {
    match off {
        0 => Some(key),
        o if o > 0 => key.add_tweak(&scalar_u64(o as u64)).ok(),
        o => {
            let neg = SecretKey::from_slice(&scalar_u64(o.unsigned_abs()).to_be_bytes())
                .ok()?
                .negate();
            key.add_tweak(&Scalar::from(neg)).ok()
        }
    }
}

fn random_keys(n: usize) -> (Vec<SecretKey>, Vec<u32>) {
    let ctx = Secp256k1::new();
    let keys: Vec<SecretKey> = (0..n).map(|_| SecretKey::new(&mut OsRng)).collect();
    let mut pts = vec![0u32; 16 * n];
    let workers = num_cpus::get().max(1);
    let chunk = n.div_ceil(workers);
    std::thread::scope(|s| {
        for (ks, ps) in keys.chunks(chunk).zip(pts.chunks_mut(16 * chunk)) {
            let ctx = &ctx;
            s.spawn(move || {
                for (k, p) in ks.iter().zip(ps.chunks_mut(16)) {
                    point_limbs(&PublicKey::from_secret_key(ctx, k), p);
                }
            });
        }
    });
    (keys, pts)
}

fn endomorphism_self_test() -> Result<(Fe, Fe), String> {
    let ctx = Secp256k1::new();
    let beta = Fe::from_be(&BETA).unwrap();
    let lambda = Scalar::from_be_bytes(LAMBDA).unwrap();
    let k = SecretKey::new(&mut OsRng);
    let p = PublicKey::from_secret_key(&ctx, &k).serialize_uncompressed();
    let q = PublicKey::from_secret_key(&ctx, &k.mul_tweak(&lambda).unwrap()).serialize_uncompressed();
    let bx = beta * Fe::from_be(p[1..33].try_into().unwrap()).unwrap();
    if bx.to_be() != q[1..33] || p[33..] != q[33..] {
        return Err("endomorphism constants self-test failed".into());
    }
    Ok((beta, beta * beta))
}

fn fe_limbs(f: Fe) -> [u32; 8] {
    limbs(&f.to_be())
}

struct Gpu {
    group:  u64,
    keys:   Vec<SecretKey>,
    lambda: Scalar,
    hits:   Vec<u32>,
}

impl Gpu {
    fn launch(&mut self, groups: u32, pattern: &Pattern, ctx: &Secp256k1<secp256k1::All>)
        -> Result<(Vec<Hit>, u32, u32), String> {
        let mut n = 0u32;
        check(unsafe { vg_run(groups as c_int, self.hits.as_mut_ptr(), &mut n) }, "kernel")?;

        let mut out = Vec::new();
        let mut bad = 0u32;
        let mut hit_tids = Vec::new();
        for h in self.hits.chunks(4).take((n as usize).min(MAX_HITS)) {
            let (tid, g, j, var) = (h[0] as usize, h[1] as u64, h[2] as i32, h[3]);
            let Some(mut key) = add_signed(self.keys[tid], (g * self.group) as i64 + j as i64) else {
                bad += 1;
                continue;
            };
            for _ in 0..var / 2 {
                key = key.mul_tweak(&self.lambda).unwrap();
            }
            if var % 2 == 1 {
                key = key.negate();
            }
            let pk = PublicKey::from_secret_key(ctx, &key).serialize_uncompressed();
            let payload = pubkey_to_payload(&pk);
            let addr = encode_base58(&payload);
            match pattern.full_check(&addr) {
                Some((digit, run_len)) => {
                    hit_tids.push(tid);
                    out.push(Hit {
                        address_b58: addr,
                        address_hex: payload_hex_addr(&payload),
                        privkey_hex: hex::encode(key.secret_bytes()),
                        digit,
                        run_len,
                    });
                }
                None => bad += 1,
            }
        }

        let step = scalar_u64(groups as u64 * self.group);
        for k in self.keys.iter_mut() {
            *k = k.add_tweak(&step).unwrap();
        }

        hit_tids.sort_unstable();
        hit_tids.dedup();
        for &tid in &hit_tids {
            let k = SecretKey::new(&mut OsRng);
            let mut p = [0u32; 16];
            point_limbs(&PublicKey::from_secret_key(ctx, &k), &mut p);
            check(unsafe { vg_set_points(p.as_ptr(), tid as c_int, 1) }, "reseed")?;
            self.keys[tid] = k;
        }
        Ok((out, n, bad))
    }
}

fn set_pattern(p: &Pattern) -> Result<(), String> {
    let (sfx, alt) = p.gpu_suffix();
    check(unsafe {
        vg_set_pattern(sfx.as_ptr(), alt.as_ptr(), sfx.len() as c_int, p.min_repeat as c_int)
    }, "pattern")?;
    let ranges = p.gpu_prefix();
    check(unsafe { vg_set_prefix(ranges.as_ptr(), (ranges.len() / 10) as c_int) }, "prefix")
}

fn self_test(gpu: &mut Gpu, pat: &Pattern, expected: f64, ctx: &Secp256k1<secp256k1::All>)
    -> Result<std::time::Duration, String> {
    set_pattern(pat)?;
    let t = Instant::now();
    let (_, n, bad) = gpu.launch(1, pat, ctx)?;
    let dt = t.elapsed();
    let ic = if pat.ignore_case { ", any case" } else { "" };
    let what = match (&pat.prefix, &pat.suffix) {
        (Some(p), _) => format!("prefix {p}{ic}, {} ranges", pat.prefix_variants()),
        (None, Some(s)) => format!("suffix {s}{ic}"),
        (None, None) => format!("{} trailing digits", pat.min_repeat),
    };
    eprintln!("gpu  self-test ({what}): {n} hits (expected ≈{expected:.0}), \
               {bad} failed CPU verification, {dt:.2?}/group");
    if bad != 0 || !(0.7..1.3).contains(&(n as f64 / expected)) {
        return Err("GPU self-test failed — results would be unreliable".into());
    }
    Ok(dt)
}

pub fn run_gpu(
    cfg:     GpuConfig,
    pattern: Arc<Pattern>,
    stop:    Arc<AtomicBool>,
    counter: Arc<AtomicU64>,
    tx:      Sender<Hit>,
) -> Result<(), String> {
    let ctx = Secp256k1::new();
    let (beta, beta2) = endomorphism_self_test()?;
    let group = unsafe { vg_group_size() } as u64;
    let ninv = unsafe { vg_ninv() } as usize;
    let half = ninv - 1;

    let mut tab = vec![0u32; 16 * ninv];
    let mut p = [0u32; 16];
    for i in 0..ninv {
        let mult = if i < half { i as u64 + 1 } else { group };
        let sk = SecretKey::from_slice(&scalar_u64(mult).to_be_bytes()).unwrap();
        point_limbs(&PublicKey::from_secret_key(&ctx, &sk), &mut p);
        tab[8 * i..8 * i + 8].copy_from_slice(&p[..8]);
        tab[8 * (ninv + i)..8 * (ninv + i) + 8].copy_from_slice(&p[8..]);
    }

    let mut name = [0 as c_char; 256];
    check(unsafe {
        vg_init(cfg.device, cfg.threads as c_int, MAX_HITS as u32, tab.as_ptr(),
                fe_limbs(beta).as_ptr(), fe_limbs(beta2).as_ptr(), name.as_mut_ptr(), 256)
    }, "init")?;
    let name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();

    let t0 = Instant::now();
    let (keys, pts) = random_keys(cfg.threads);
    check(unsafe { vg_set_points(pts.as_ptr(), 0, cfg.threads as c_int) }, "upload")?;
    eprintln!("gpu  {name}  threads={}  keys/launch-group={}  seeded in {:.2?}",
              cfg.threads, cfg.threads as u64 * group * 6, t0.elapsed());

    let mut gpu = Gpu {
        group,
        keys,
        lambda: Scalar::from_be_bytes(LAMBDA).unwrap(),
        hits: vec![0u32; 4 * MAX_HITS],
    };

    let per_group = cfg.threads as f64 * group as f64 * 6.0;
    let test_pat = Pattern::new(3, None, None, false)?;
    let dt = self_test(&mut gpu, &test_pat, per_group * 9.0 / 58f64.powi(3), &ctx)?;
    counter.fetch_add(cfg.threads as u64 * group * 6, Ordering::Relaxed);

    if pattern.prefix.is_some() {
        let test = (2..=12)
            .map(|len| Pattern::new(0, None, Some(&"T".repeat(len)), pattern.ignore_case).unwrap())
            .take_while(|p| per_group * p.prefix_fraction() >= 500.0)
            .last()
            .filter(|p| per_group * p.prefix_fraction() <= MAX_HITS as f64 / 2.0);
        match test {
            Some(p) => {
                self_test(&mut gpu, &p, per_group * p.prefix_fraction(), &ctx)?;
                counter.fetch_add(cfg.threads as u64 * group * 6, Ordering::Relaxed);
            }
            None => eprintln!("gpu  prefix self-test skipped (--gpu-threads too small)"),
        }
    }

    if pattern.ignore_case && pattern.suffix.is_some() {
        let p = Pattern::new(0, Some("aaa"), None, true)?;
        self_test(&mut gpu, &p, per_group * 8.0 / 58f64.powi(3), &ctx)?;
        counter.fetch_add(cfg.threads as u64 * group * 6, Ordering::Relaxed);
    }

    let groups = ((TARGET_LAUNCH.as_secs_f64() / dt.as_secs_f64()) as u32).clamp(1, 1 << 16);
    set_pattern(&pattern)?;
    let per_launch = cfg.threads as u64 * group * 6 * groups as u64;

    while !stop.load(Ordering::Relaxed) {
        let (hits, n, bad) = gpu.launch(groups, &pattern, &ctx)?;
        counter.fetch_add(per_launch, Ordering::Relaxed);
        if n as usize > MAX_HITS {
            eprintln!("gpu  warning: {} hits lost (buffer full) — pattern too easy", n as usize - MAX_HITS);
        }
        if bad != 0 {
            eprintln!("gpu  warning: {bad} GPU hits failed CPU verification (dropped)");
        }
        for h in hits {
            if tx.send(h).is_err() {
                return Ok(());
            }
        }
    }
    Ok(())
}
