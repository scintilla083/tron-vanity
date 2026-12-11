const ALPHA: &[u8; 58] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

const DIGIT_IDXS: [u64; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8];

pub struct Pattern {
    pub min_repeat:  usize,
    pub suffix:      Option<String>,
    pub prefix:      Option<String>,
    pub ignore_case: bool,

    prefix_ranges: Vec<([u8; 20], [u8; 20])>,

    repeat_mod: u64,
    repeat_targets: Vec<u64>,

    suffix_mod: u64,
    suffix_targets: Vec<u64>,
}

const MAX_VARIANTS: usize = 4096;

fn other_case(c: u8) -> Option<u8> {
    let o = if c.is_ascii_lowercase() { c.to_ascii_uppercase() } else { c.to_ascii_lowercase() };
    (o != c && ALPHA.contains(&o)).then_some(o)
}

fn spellings(s: &str, ignore_case: bool, keep_first: bool) -> Result<Vec<String>, String> {
    let mut out = vec![String::new()];
    for (i, ch) in s.chars().enumerate() {
        let c = ch as u8;
        let mut opts: Vec<u8> = Vec::with_capacity(2);
        if ch.is_ascii() && ALPHA.contains(&c) {
            opts.push(c);
        }
        if ignore_case && ch.is_ascii() && !(keep_first && i == 0) {
            opts.extend(other_case(c));
        }
        if opts.is_empty() {
            return Err(format!("character '{ch}' is not in the Base58 alphabet (no 0, O, I, l)"));
        }
        if out.len() * opts.len() > MAX_VARIANTS {
            return Err(format!("too many case variants (max {MAX_VARIANTS}) — shorten the pattern"));
        }
        out = out
            .iter()
            .flat_map(|p| opts.iter().map(move |&o| format!("{p}{}", o as char)))
            .collect();
    }
    Ok(out)
}

fn eq_char(a: u8, b: u8, ignore_case: bool) -> bool {
    a == b || (ignore_case && a.eq_ignore_ascii_case(&b))
}

impl Pattern {
    pub fn new(
        min_repeat:  usize,
        suffix:      Option<&str>,
        prefix:      Option<&str>,
        ignore_case: bool,
    ) -> Result<Self, String> {
        let suffix = suffix.filter(|s| !s.is_empty());
        let prefix = prefix.filter(|s| !s.is_empty());
        if min_repeat == 0 && suffix.is_none() && prefix.is_none() {
            return Err("need --min-repeat >= 1, a --suffix or a --prefix".into());
        }
        if min_repeat > 10 {
            return Err("--min-repeat is at most 10".into());
        }
        if suffix.is_some_and(|s| s.len() > 10) {
            return Err("--suffix is at most 10 characters".into());
        }
        if prefix.map_or(0, str::len) + suffix.map_or(0, str::len) > ADDR_LEN {
            return Err(format!("--prefix and --suffix together exceed {ADDR_LEN} characters"));
        }

        let mut prefix_ranges = Vec::new();
        if let Some(p) = prefix {
            let variants = spellings(p, ignore_case, true).map_err(|e| format!("prefix {e}"))?;
            prefix_ranges = variants.iter().filter_map(|v| prefix_bounds(v)).collect();
            if prefix_ranges.is_empty() {
                return Err(prefix_error(p));
            }
            prefix_ranges.sort();
        }

        let repeat_mod = pow58(min_repeat);
        let repeat_targets: Vec<u64> = DIGIT_IDXS
            .iter()
            .map(|&idx| repeated_residue(idx, min_repeat))
            .collect();

        let (suffix_mod, suffix_targets) = match suffix {
            None => (0u64, Vec::new()),
            Some(s) => {
                let m = pow58(s.len());
                let mut t: Vec<u64> = spellings(s, ignore_case, false)
                    .map_err(|e| format!("suffix {e}"))?
                    .iter()
                    .map(|v| string_residue(v, m))
                    .collect();
                t.sort_unstable();
                (m, t)
            }
        };

        Ok(Self {
            min_repeat,
            suffix: suffix.map(String::from),
            prefix: prefix.map(String::from),
            ignore_case,
            prefix_ranges,
            repeat_mod,
            repeat_targets,
            suffix_mod,
            suffix_targets,
        })
    }

    pub fn prefix_variants(&self) -> usize {
        self.prefix_ranges.len()
    }

    #[inline(always)]
    pub fn prefix_ok(&self, raw: &[u8; 21]) -> bool {
        if self.prefix_ranges.is_empty() {
            return true;
        }
        let body: &[u8] = &raw[1..];
        let i = self.prefix_ranges.partition_point(|(lo, _)| &lo[..] <= body);
        i > 0 && body <= &self.prefix_ranges[i - 1].1[..]
    }

    #[cfg_attr(not(has_cuda), allow(dead_code))]
    pub fn gpu_prefix(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(10 * self.prefix_ranges.len());
        for (lo, hi) in &self.prefix_ranges {
            for b in [lo, hi] {
                out.extend(b.chunks(4).map(|w| u32::from_be_bytes(w.try_into().unwrap())));
            }
        }
        out
    }

    #[cfg_attr(not(has_cuda), allow(dead_code))]
    pub fn prefix_fraction(&self) -> f64 {
        if self.prefix_ranges.is_empty() {
            return 1.0;
        }
        let f = |b: &[u8; 20]| b.iter().fold(0f64, |a, &x| a * 256.0 + x as f64);
        self.prefix_ranges.iter().map(|(lo, hi)| f(hi) - f(lo) + 1.0).sum::<f64>() / 2f64.powi(160)
    }

    #[inline(always)]
    pub fn pre_check(&self, payload: &[u8; 25]) -> bool {
        if self.suffix_mod > 0 {
            let n = mod_bytes(payload, self.suffix_mod);
            if self.suffix_targets.binary_search(&n).is_err() {
                return false;
            }
        }

        if self.min_repeat == 0 {
            return true;
        }
        let n = mod_bytes(payload, self.repeat_mod);
        self.repeat_targets.contains(&n)
    }

    #[cfg_attr(not(has_cuda), allow(dead_code))]
    pub fn gpu_suffix(&self) -> (Vec<u8>, Vec<u8>) {
        let idx = |c: u8| ALPHA.iter().position(|&a| a == c).unwrap() as u8;
        let s = self.suffix.as_deref().unwrap_or("");
        let mut main = Vec::new();
        let mut alt = Vec::new();
        for ch in s.bytes().rev() {
            let twin = if self.ignore_case { other_case(ch) } else { None };
            let (m, a) = match (ALPHA.contains(&ch), twin) {
                (true, Some(t)) => (ch, t),
                (true, None) => (ch, ch),
                (false, Some(t)) => (t, t),
                (false, None) => unreachable!("validated in Pattern::new"),
            };
            main.push(idx(m));
            alt.push(idx(a));
        }
        (main, alt)
    }

    pub fn full_check(&self, addr: &str) -> Option<(char, usize)> {
        let a = addr.as_bytes();
        if let Some(ref pre) = self.prefix {
            let p = pre.as_bytes();
            if a.len() < p.len() || !p.iter().zip(a).all(|(&x, &y)| eq_char(x, y, self.ignore_case)) {
                return None;
            }
        }
        if let Some(ref suf) = self.suffix {
            let s = suf.as_bytes();
            if a.len() < s.len()
                || !s.iter().zip(&a[a.len() - s.len()..]).all(|(&x, &y)| eq_char(x, y, self.ignore_case))
            {
                return None;
            }
        }
        if self.min_repeat == 0 {
            let b = addr.as_bytes();
            let last = *b.last()?;
            let run = b.iter().rev().take_while(|&&c| c == last).count();
            return Some((last as char, run));
        }
        trailing_digit_run(addr, self.min_repeat)
    }
}

const ADDR_LEN: usize = 34;

type Big = [u32; 8];

fn big_mul_add(a: &mut Big, mul: u32, add: u32) {
    let mut c = add as u64;
    for l in a.iter_mut() {
        c += *l as u64 * mul as u64;
        *l = c as u32;
        c >>= 32;
    }
    assert!(c == 0, "Big overflow");
}

fn big_cmp(a: &Big, b: &Big) -> std::cmp::Ordering {
    a.iter().rev().cmp(b.iter().rev())
}

fn prefix_bounds(p: &str) -> Option<([u8; 20], [u8; 20])> {
    if p.len() > ADDR_LEN {
        return None;
    }
    let mut lo: Big = [0; 8];
    for c in p.bytes() {
        let idx = ALPHA.iter().position(|&a| a == c)? as u32;
        big_mul_add(&mut lo, 58, idx);
    }
    let mut hi = lo;
    big_mul_add(&mut hi, 1, 1);
    for _ in p.len()..ADDR_LEN {
        big_mul_add(&mut lo, 58, 0);
        big_mul_add(&mut hi, 58, 0);
    }
    for l in hi.iter_mut() {
        let (v, borrow) = l.overflowing_sub(1);
        *l = v;
        if !borrow { break; }
    }

    let mut min: Big = [0; 8];
    min[6] = 0x41;
    let mut max: Big = [u32::MAX; 8];
    max[6] = 0x41;
    max[7] = 0;
    if big_cmp(&lo, &min).is_lt() { lo = min; }
    if big_cmp(&hi, &max).is_gt() { hi = max; }
    if big_cmp(&lo, &hi).is_gt() {
        return None;
    }

    let body = |n: &Big| -> [u8; 20] {
        let mut b = [0u8; 20];
        for (i, limb) in (1..=5).rev().enumerate() {
            b[4 * i..4 * i + 4].copy_from_slice(&n[limb].to_be_bytes());
        }
        b
    };
    Some((body(&lo), body(&hi)))
}

fn prefix_error(p: &str) -> String {
    if !p.starts_with('T') {
        return format!("prefix '{p}' is impossible: every TRON address starts with 'T'");
    }
    if p.len() > ADDR_LEN {
        return format!("prefix '{p}' is longer than a TRON address ({ADDR_LEN} characters)");
    }
    let second: String = ALPHA
        .iter()
        .map(|&c| c as char)
        .filter(|&c| prefix_bounds(&format!("T{c}")).is_some())
        .collect();
    if p.len() >= 2 && second.contains(&p[1..2]) {
        return format!(
            "prefix '{p}' is impossible: it lies past the edge of the TRON address range \
             (with 2nd character '9' or 'Z' only some continuations exist)"
        );
    }
    format!("prefix '{p}' is impossible: the 2nd character of a TRON address is one of {second}")
}

fn pow58(n: usize) -> u64 {
    58u64.checked_pow(n as u32)
        .expect("58^n overflows u64 — pattern check length too large (max ~10)")
}

fn repeated_residue(idx: u64, len: usize) -> u64 {
    let mut geo: u128 = 0;
    let mut p:   u128 = 1;
    for _ in 0..len {
        geo += p;
        p   *= 58;
    }
    ((idx as u128 * geo) % p) as u64
}

fn string_residue(s: &str, modulus: u64) -> u64 {
    let m = modulus as u128;
    let mut residue: u128 = 0;
    let mut power:   u128 = 1;
    for ch in s.chars().rev() {
        let idx = ALPHA.iter().position(|&b| b == ch as u8).unwrap() as u128;
        residue = (residue + idx * power) % m;
        power   = (power * 58) % m;
    }
    residue as u64
}

#[inline(always)]
fn mod_bytes(data: &[u8], m: u64) -> u64 {
    let m128 = m as u128;
    let mut n: u128 = 0;
    for &b in data {
        n = (n * 256 + b as u128) % m128;
    }
    n as u64
}

fn trailing_digit_run(addr: &str, min: usize) -> Option<(char, usize)> {
    let bytes = addr.as_bytes();
    let last  = *bytes.last()?;
    if !last.is_ascii_digit() {
        return None;
    }
    let count = bytes.iter().rev().take_while(|&&b| b == last).count();
    if count >= min {
        Some((last as char, count))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::address::{encode_base58, raw_to_payload};
    use rand::Rng;

    #[test]
    fn prefix_filter_matches_base58() {
        let mut rng = rand::thread_rng();
        for pre in ["T", "TR", "T9", "TZ", "TRo", "TZ1", "T9z", "TXyz"] {
            let p = Pattern::new(0, None, Some(pre), false).unwrap();
            let (mut pass, mut hit) = (0, 0);
            for _ in 0..200_000 {
                let mut raw = [0u8; 21];
                raw[0] = 0x41;
                rng.fill(&mut raw[1..]);
                if rng.gen::<bool>() {
                    raw[1..].copy_from_slice(&p.prefix_ranges[0].0);
                    let k = rng.gen_range(0..20);
                    rng.fill(&mut raw[1 + k..]);
                }
                let ok = p.prefix_ok(&raw);
                let real = encode_base58(&raw_to_payload(&raw)).starts_with(pre);
                let boundary = raw[1..] == p.prefix_ranges[0].0 || raw[1..] == p.prefix_ranges[0].1;
                assert!(ok == real || (ok && boundary), "prefix {pre} raw {}", hex::encode(raw));
                pass += ok as u32;
                hit += real as u32;
            }
            assert!(hit > 1000 && pass >= hit, "{pre}: {pass} {hit}");
        }
    }

    #[test]
    fn impossible_prefixes_rejected() {
        for pre in ["X", "Ta", "T1", "TZz", "T9A"] {
            assert!(Pattern::new(0, None, Some(pre), false).is_err(), "{pre}");
        }
    }

    #[test]
    fn ignore_case_variants() {
        let p = Pattern::new(0, None, Some("TAnonymous"), true).unwrap();
        assert_eq!(p.prefix_variants(), 64);
        assert!(Pattern::new(0, None, Some("TGold"), false).is_err());
        assert!(Pattern::new(0, None, Some("TGold"), true).is_ok());
        assert!(Pattern::new(0, Some("lOl"), None, true).is_ok());
        assert_eq!(Pattern::new(0, Some("aZ9"), None, true).unwrap().suffix_targets.len(), 4);
    }

    #[test]
    fn ignore_case_matches_base58() {
        let mut rng = rand::thread_rng();
        let p = Pattern::new(0, Some("ab"), Some("TXyz"), true).unwrap();
        let (mut found, mut tried) = (0, 0);
        while found < 300 {
            let mut raw = [0u8; 21];
            raw[0] = 0x41;
            rng.fill(&mut raw[1..]);
            let (lo, _) = p.prefix_ranges[rng.gen_range(0..p.prefix_ranges.len())];
            raw[1..4].copy_from_slice(&lo[..3]);
            let payload = raw_to_payload(&raw);
            let addr = encode_base58(&payload);
            let lower = addr.to_ascii_lowercase();
            let real = lower.starts_with("txyz") && lower.ends_with("ab");
            let fast = p.prefix_ok(&raw) && p.pre_check(&payload);
            let full = fast && p.full_check(&addr).is_some();
            assert!(!real || fast, "filter missed {addr}");
            assert_eq!(full, real, "{addr}");
            found += real as u32;
            tried += 1;
            assert!(tried < 50_000_000);
        }
    }
}
