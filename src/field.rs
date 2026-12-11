const P: [u64; 4] = [
    0xFFFFFFFEFFFFFC2F,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
];

const P_NEG: u64 = (1u64 << 32) + 977;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Fe(pub [u64; 4]);

impl Fe {
    pub const ZERO: Self = Self([0, 0, 0, 0]);
    pub const ONE: Self = Self([1, 0, 0, 0]);

    pub fn from_be(b: &[u8; 32]) -> Option<Self> {
        let mut v = [0u64; 4];
        for i in 0..4 {
            v[3 - i] = u64::from_be_bytes(b[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        let fe = Self(v);
        if fe.is_lt_p() { Some(fe) } else { None }
    }

    pub fn to_be(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[(3 - i) * 8..(4 - i) * 8].copy_from_slice(&self.0[i].to_be_bytes());
        }
        out
    }

    #[inline(always)]
    fn is_lt_p(&self) -> bool {
        for i in (0..4).rev() {
            if self.0[i] < P[i] {
                return true;
            }
            if self.0[i] > P[i] {
                return false;
            }
        }
        false
    }

    #[inline(always)]
    fn reduce_once(self) -> Self {
        if self.is_lt_p() {
            self
        } else {
            self.sub_p_unchecked()
        }
    }

    #[inline(always)]
    fn sub_p_unchecked(self) -> Self {
        let mut r = [0u64; 4];
        let mut borrow = 0u64;
        for i in 0..4 {
            let (a, o1) = self.0[i].overflowing_sub(P[i]);
            let (b, o2) = a.overflowing_sub(borrow);
            r[i] = b;
            borrow = (o1 | o2) as u64;
        }
        Self(r)
    }

    #[inline]
    pub fn square(self) -> Self {
        self * self
    }

    pub fn invert(self) -> Option<Self> {
        if self == Self::ZERO {
            return None;
        }
        let exp = [0xFFFFFFFEFFFFFC2Du64, !0u64, !0u64, !0u64];

        let mut result = Self::ONE;
        for i in (0..4).rev() {
            for bit in (0..64).rev() {
                result = result.square();
                if (exp[i] >> bit) & 1 == 1 {
                    result = result * self;
                }
            }
        }
        Some(result)
    }
}

impl std::ops::Add for Fe {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut r = [0u64; 4];
        let mut carry = 0u64;
        for i in 0..4 {
            let s = self.0[i] as u128 + rhs.0[i] as u128 + carry as u128;
            r[i] = s as u64;
            carry = (s >> 64) as u64;
        }
        if carry > 0 {
            let mut c: u128 = P_NEG as u128;
            for i in 0..4 {
                let v = r[i] as u128 + c;
                r[i] = v as u64;
                c = v >> 64;
                if c == 0 {
                    break;
                }
            }
            Self(r)
        } else {
            Self(r).reduce_once()
        }
    }
}

impl std::ops::Sub for Fe {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut r = [0u64; 4];
        let mut borrow = 0u64;
        for i in 0..4 {
            let (a, o1) = self.0[i].overflowing_sub(rhs.0[i]);
            let (b, o2) = a.overflowing_sub(borrow);
            r[i] = b;
            borrow = (o1 | o2) as u64;
        }
        if borrow > 0 {
            let mut c: u128 = 0;
            for i in 0..4 {
                let v = r[i] as u128 + P[i] as u128 + c;
                r[i] = v as u64;
                c = v >> 64;
            }
        }
        Self(r)
    }
}

impl std::ops::Neg for Fe {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        if self == Self::ZERO {
            Self::ZERO
        } else {
            let p = Self(P);
            p - self
        }
    }
}

impl std::ops::Mul for Fe {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut c = [0u64; 8];
        for i in 0..4 {
            let mut carry: u128 = 0;
            for j in 0..4 {
                let prod = self.0[i] as u128 * rhs.0[j] as u128
                    + c[i + j] as u128
                    + carry;
                c[i + j] = prod as u64;
                carry = prod >> 64;
            }
            c[i + 4] = carry as u64;
        }
        Self::reduce512(&c)
    }
}

impl Fe {
    fn reduce512(c: &[u64; 8]) -> Self {
        let mut t = [0u64; 5];
        let mut carry: u128 = 0;
        for i in 0..4 {
            let v = c[i] as u128 + c[i + 4] as u128 * P_NEG as u128 + carry;
            t[i] = v as u64;
            carry = v >> 64;
        }
        t[4] = carry as u64;

        if t[4] > 0 {
            let mut c2: u128 = t[4] as u128 * P_NEG as u128;
            t[4] = 0;
            for i in 0..4 {
                let v = t[i] as u128 + c2;
                t[i] = v as u64;
                c2 = v >> 64;
                if c2 == 0 {
                    break;
                }
            }
        }

        let fe = Self([t[0], t[1], t[2], t[3]]);
        fe.reduce_once()
    }
}
