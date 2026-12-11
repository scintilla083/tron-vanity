use crate::address::{encode_base58, payload_hex_addr, pubkey_to_raw, raw_to_payload};
use crate::ec::{Walker, BATCH};
use crate::pattern::Pattern;
use crossbeam_channel::Sender;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};

pub struct Hit {
    pub address_b58: String,
    pub address_hex: String,
    pub privkey_hex: String,
    pub digit:       char,
    pub run_len:     usize,
}

const FLUSH_BATCHES: u64 = 8;

pub fn scan_thread(
    pattern: Arc<Pattern>,
    stop:    Arc<AtomicBool>,
    counter: Arc<AtomicU64>,
    tx:      Sender<Hit>,
) {
    let mut walker  = Walker::from_random_start();
    let mut keys    = [[0u8; 32]; BATCH];
    let mut pubkeys = [[0u8; 65]; BATCH];
    let mut local_batches = 0u64;

    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }

        walker.next_batch(&mut keys, &mut pubkeys);
        local_batches += 1;

        if local_batches >= FLUSH_BATCHES {
            counter.fetch_add(local_batches * BATCH as u64, Ordering::Relaxed);
            local_batches = 0;
        }

        for i in 0..BATCH {
            let raw = pubkey_to_raw(&pubkeys[i]);

            if !pattern.prefix_ok(&raw) {
                continue;
            }
            let payload = raw_to_payload(&raw);

            if !pattern.pre_check(&payload) {
                continue;
            }

            let addr_b58 = encode_base58(&payload);
            if let Some((digit, run_len)) = pattern.full_check(&addr_b58) {
                let hit = Hit {
                    address_b58: addr_b58,
                    address_hex: payload_hex_addr(&payload),
                    privkey_hex: hex::encode(keys[i]),
                    digit,
                    run_len,
                };
                if tx.send(hit).is_err() {
                    stop.store(true, Ordering::Relaxed);
                    counter.fetch_add(local_batches * BATCH as u64, Ordering::Relaxed);
                    return;
                }
                walker = Walker::from_random_start();
                break;
            }
        }
    }

    counter.fetch_add(local_batches * BATCH as u64, Ordering::Relaxed);
}
