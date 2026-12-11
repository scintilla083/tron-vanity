use crate::field::Fe;
use rand::{rngs::OsRng, RngCore};
use secp256k1::{PublicKey, Secp256k1, SecretKey};
use std::sync::OnceLock;

pub const BATCH: usize = 64;

const GX: [u8; 32] = [
    0x79, 0xBE, 0x66, 0x7E, 0xF9, 0xDC, 0xBB, 0xAC,
    0x55, 0xA0, 0x62, 0x95, 0xCE, 0x87, 0x0B, 0x07,
    0x02, 0x9B, 0xFC, 0xDB, 0x2D, 0xCE, 0x28, 0xD9,
    0x59, 0xF2, 0x81, 0x5B, 0x16, 0xF8, 0x17, 0x98,
];
const GY: [u8; 32] = [
    0x48, 0x3A, 0xDA, 0x77, 0x26, 0xA3, 0xC4, 0x65,
    0x5D, 0xA4, 0xFB, 0xFC, 0x0E, 0x11, 0x08, 0xA8,
    0xFD, 0x17, 0xB4, 0x48, 0xA6, 0x85, 0x54, 0x19,
    0x9C, 0x47, 0xD0, 0x8F, 0xFB, 0x10, 0xD4, 0xB8,
];

fn gx() -> Fe {
    static GX_FE: OnceLock<Fe> = OnceLock::new();
    *GX_FE.get_or_init(|| Fe::from_be(&GX).unwrap())
}

fn gy() -> Fe {
    static GY_FE: OnceLock<Fe> = OnceLock::new();
    *GY_FE.get_or_init(|| Fe::from_be(&GY).unwrap())
}

fn secp_ctx() -> &'static Secp256k1<secp256k1::All> {
    static CTX: OnceLock<Secp256k1<secp256k1::All>> = OnceLock::new();
    CTX.get_or_init(Secp256k1::new)
}

#[derive(Clone, Copy)]
struct Jac {
    x: Fe,
    y: Fe,
    z: Fe,
}

impl Jac {
    fn from_affine(x: Fe, y: Fe) -> Self {
        Self { x, y, z: Fe::ONE }
    }

    #[inline]
    fn add_affine(&self, ax: Fe, ay: Fe) -> Self {
        let z1sq  = self.z.square();
        let z1cu  = z1sq * self.z;
        let u2    = ax * z1sq;
        let s2    = ay * z1cu;
        let h     = u2 - self.x;
        let r     = s2 - self.y;
        let h2    = h.square();
        let h3    = h2 * h;
        let x1h2  = self.x * h2;
        let x3    = r.square() - h3 - x1h2 - x1h2;
        let y3    = r * (x1h2 - x3) - self.y * h3;
        let z3    = h * self.z;
        Self { x: x3, y: y3, z: z3 }
    }
}

fn batch_normalize(
    points:  &[Jac; BATCH],
    out_xs:  &mut [[u8; 32]; BATCH],
    out_ys:  &mut [[u8; 32]; BATCH],
) {
    let mut acc = [Fe::ONE; BATCH];
    acc[0] = points[0].z;
    for i in 1..BATCH {
        acc[i] = acc[i - 1] * points[i].z;
    }

    let inv_all: Fe = match acc[BATCH - 1].invert() {
        Some(v) => v,
        None    => {
            for i in 0..BATCH {
                if let Some(iz) = points[i].z.invert() {
                    let iz2 = iz.square();
                    let iz3 = iz2 * iz;
                    out_xs[i] = (points[i].x * iz2).to_be();
                    out_ys[i] = (points[i].y * iz3).to_be();
                }
            }
            return;
        }
    };

    let mut inv: Fe = inv_all;
    for i in (1..BATCH).rev() {
        let inv_zi: Fe = inv * acc[i - 1];
        inv = inv * points[i].z;
        let iz2 = inv_zi.square();
        let iz3 = iz2 * inv_zi;
        out_xs[i] = (points[i].x * iz2).to_be();
        out_ys[i] = (points[i].y * iz3).to_be();
    }
    let iz2 = inv.square();
    let iz3 = iz2 * inv;
    out_xs[0] = (points[0].x * iz2).to_be();
    out_ys[0] = (points[0].y * iz3).to_be();
}

pub struct Walker {
    point:     Jac,
    key_bytes: [u8; 32],
}

impl Walker {
    pub fn from_random_start() -> Self {
        let mut rng = OsRng;
        let mut key_bytes = [0u8; 32];
        loop {
            rng.fill_bytes(&mut key_bytes);
            if let Ok(sk) = SecretKey::from_slice(&key_bytes) {
                let ctx    = secp_ctx();
                let pubkey = PublicKey::from_secret_key(ctx, &sk);
                let raw    = pubkey.serialize_uncompressed();
                let x = Fe::from_be(raw[1..33].try_into().unwrap()).unwrap();
                let y = Fe::from_be(raw[33..65].try_into().unwrap()).unwrap();
                return Self {
                    point: Jac::from_affine(x, y),
                    key_bytes,
                };
            }
        }
    }

    pub fn next_batch(
        &mut self,
        keys:    &mut [[u8; 32]; BATCH],
        pubkeys: &mut [[u8; 65]; BATCH],
    ) {
        let ax = gx();
        let ay = gy();

        let mut batch = [Jac { x: Fe::ZERO, y: Fe::ZERO, z: Fe::ONE }; BATCH];
        for i in 0..BATCH {
            self.point = self.point.add_affine(ax, ay);
            increment_be32(&mut self.key_bytes);
            keys[i]  = self.key_bytes;
            batch[i] = self.point;
        }

        let mut xs = [[0u8; 32]; BATCH];
        let mut ys = [[0u8; 32]; BATCH];
        batch_normalize(&batch, &mut xs, &mut ys);

        for i in 0..BATCH {
            pubkeys[i][0] = 0x04;
            pubkeys[i][1..33].copy_from_slice(&xs[i]);
            pubkeys[i][33..65].copy_from_slice(&ys[i]);
        }
    }
}

#[inline(always)]
pub fn increment_be32(n: &mut [u8; 32]) {
    for b in n.iter_mut().rev() {
        let (v, carry) = b.overflowing_add(1);
        *b = v;
        if !carry {
            return;
        }
    }
}
