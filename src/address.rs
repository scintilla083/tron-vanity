use sha2::{Digest, Sha256};
use tiny_keccak::{Hasher, Keccak};

#[inline]
pub fn keccak256(data: &[u8]) -> [u8; 32] {
    let mut h = Keccak::v256();
    let mut out = [0u8; 32];
    h.update(data);
    h.finalize(&mut out);
    out
}

#[inline]
pub fn tron_checksum(data: &[u8]) -> [u8; 4] {
    let h1 = Sha256::digest(data);
    let h2 = Sha256::digest(h1);
    [h2[0], h2[1], h2[2], h2[3]]
}

#[inline]
pub fn pubkey_to_payload(pubkey: &[u8; 65]) -> [u8; 25] {
    raw_to_payload(&pubkey_to_raw(pubkey))
}

#[inline]
pub fn pubkey_to_raw(pubkey: &[u8; 65]) -> [u8; 21] {
    let hash = keccak256(&pubkey[1..]);

    let mut raw = [0u8; 21];
    raw[0] = 0x41;
    raw[1..].copy_from_slice(&hash[12..]);
    raw
}

#[inline]
pub fn raw_to_payload(raw: &[u8; 21]) -> [u8; 25] {
    let chk = tron_checksum(raw);

    let mut payload = [0u8; 25];
    payload[..21].copy_from_slice(raw);
    payload[21..].copy_from_slice(&chk);
    payload
}

#[inline]
pub fn encode_base58(payload: &[u8; 25]) -> String {
    bs58::encode(payload).into_string()
}

#[inline]
pub fn payload_hex_addr(payload: &[u8; 25]) -> String {
    hex::encode(&payload[..21])
}
