// SPDX-License-Identifier: GPL-3.0-or-later
//! Deterministic, fixed-seed pseudo-random number generation for NN-xTB
//! training.
//!
//! Training runs must be bit-reproducible across repeated invocations and
//! across platforms: the same seed has to give the same initial weights, the
//! same train/validation split and the same batch order, otherwise a reported
//! model cannot be regenerated. The crate deliberately carries no external
//! RNG dependency (`rand` and friends are out of scope for the dependency
//! policy), and the generators below are small enough to inline here.
//!
//! Everything in this module is integer arithmetic on `u64`/`u32` with
//! explicit wrapping semantics, so the streams are identical on every target
//! regardless of pointer width, endianness or optimization level. The only
//! floating-point steps are the final conversions in [`Pcg32::next_f64`] and
//! [`Pcg32::normal`]; the former is an exact power-of-two scaling and the
//! latter uses IEEE-754 `ln`/`sqrt`/`cos`, which are correctly rounded to
//! within the usual libm tolerances but are *not* guaranteed bit-identical
//! across libm implementations. Integer streams and the uniform `f64` stream
//! are bit-exact everywhere; only [`Pcg32::normal`] inherits the host libm's
//! last-bit behaviour.
//!
//! Algorithms:
//!
//! * `SplitMix64` — Steele, Lea and Vigna, *Fast splittable pseudorandom
//!   number generators*, OOPSLA 2014. Used only as a seed expander: a single
//!   user-facing seed is mixed into several well-separated generator seeds so
//!   that closely spaced user seeds (0, 1, 2, ...) do not produce correlated
//!   streams.
//! * `PCG-XSH-RR 64/32` — Melissa E. O'Neill, *PCG: A Family of Simple Fast
//!   Space-Efficient Statistically Good Algorithms for Random Number
//!   Generation*, Harvey Mudd College technical report HMC-CS-2014-0905.
//!   Used as the working generator: 64-bit LCG state, 32-bit permuted output,
//!   with independent streams selected by the increment.

/// SplitMix64 (Steele-Lea-Vigna): a 64-bit state, 64-bit output generator
/// with a fixed additive step and a strong output mix.
///
/// Its period is exactly 2^64 and every state is visited once, which makes it
/// ideal for expanding one seed into several independent generator seeds. It
/// is used here for seeding only, never as the sampling generator.
#[derive(Clone, Copy, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Golden-ratio odd increment `floor(2^64 / phi) | 1`.
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
    const MIX1: u64 = 0xBF58_476D_1CE4_E5B9;
    const MIX2: u64 = 0x94D0_49BB_1331_11EB;

    /// Creates a generator from `seed`. Every `u64` is a valid seed; there are
    /// no degenerate values.
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the state and returns the next 64-bit output.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(Self::GAMMA);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(Self::MIX1);
        z = (z ^ (z >> 27)).wrapping_mul(Self::MIX2);
        z ^ (z >> 31)
    }
}

/// PCG-XSH-RR 64/32 (O'Neill): a 64-bit LCG whose state is permuted down to a
/// 32-bit output by an xorshift followed by a random rotation.
///
/// The increment `inc` is always odd and selects one of 2^63 distinct streams;
/// two generators with different `stream` ids never overlap in the sense that
/// they walk different orbits of the LCG.
#[derive(Clone, Copy, Debug)]
pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    /// Knuth/`pcg32` LCG multiplier.
    const MULT: u64 = 6_364_136_223_846_793_005;

    /// Creates a generator on stream `stream` seeded with `seed`.
    ///
    /// This reproduces the canonical `pcg32_srandom_r` sequence exactly:
    /// the increment is `(stream << 1) | 1`, the state starts at zero, is
    /// advanced once, has the seed added, and is advanced once more. Matching
    /// it byte for byte is what lets the published `pcg32_demo` test vectors
    /// be used as a correctness check (see the unit tests).
    #[inline]
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut rng = Self {
            state: 0,
            inc: (stream << 1) | 1,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(seed);
        rng.step();
        rng
    }

    /// Advances the underlying LCG by one step without producing output.
    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc);
    }

    /// Returns the next 32-bit output (the XSH-RR permutation of the *pre*
    /// advance state, as required by the reference implementation).
    #[inline]
    fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(Self::MULT).wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Returns the next 64-bit output, built from two 32-bit outputs with the
    /// first draw as the high word. The word order is part of the reproducible
    /// contract and must not be swapped.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let hi = u64::from(self.next_u32());
        let lo = u64::from(self.next_u32());
        (hi << 32) | lo
    }

    /// Returns a uniform sample in `[0, 1)` with 53-bit (full `f64` mantissa)
    /// resolution.
    ///
    /// The top 53 bits of a 64-bit output are scaled by an exact power of two,
    /// so the conversion is rounding-free and the value can never reach 1.0.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Returns a sample from the standard normal distribution `N(0, 1)` using
    /// the trigonometric Box-Muller transform.
    ///
    /// Box-Muller produces a *pair* of independent normals from a pair of
    /// uniforms; only the cosine branch is used and the sine branch is
    /// discarded. That halves throughput but keeps the generator stateless,
    /// which matters far more here: a cached second value would make the
    /// output depend on how many draws happened earlier, so interleaving or
    /// reordering call sites would silently change results. Weight
    /// initialization happens once per run and is never the bottleneck.
    ///
    /// `u1` is clamped away from zero so that `ln(u1)` stays finite in the
    /// (astronomically unlikely, but reachable) case `next_f64() == 0.0`.
    #[inline]
    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-300);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Shuffles `slice` in place with the Fisher-Yates algorithm, iterating
    /// `i` from `len - 1` down to 1 and swapping element `i` with a uniformly
    /// chosen element in `0..=i`.
    ///
    /// The index is drawn as `next_u64() % (i + 1)`, which carries a modulo
    /// bias of order `(i + 1) / 2^64`. For any slice length that fits in
    /// memory this is below `10^-9` relative and utterly negligible next to
    /// the sampling noise of a training run; rejection sampling is avoided
    /// deliberately because it makes the number of generator draws
    /// data-dependent, and a fixed draw count is what keeps shuffles
    /// reproducible. Determinism is the requirement here, statistical
    /// perfection is not.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            slice.swap(i, j);
        }
    }
}

/// The three independent generator streams used by an NN-xTB training run.
///
/// Keeping them separate means that changing one part of the pipeline does not
/// perturb the others: re-running with a different batch size still yields the
/// same initial parameters and the same dataset split, so ablations stay
/// comparable.
///
/// * `init` — parameter (weight/bias) initialization.
/// * `data` — dataset train/validation/test split.
/// * `batch` — batch order (per-epoch shuffling).
#[derive(Clone, Copy, Debug)]
pub struct RngStreams {
    /// Parameter initialization stream.
    pub init: Pcg32,
    /// Dataset split stream.
    pub data: Pcg32,
    /// Batch order stream.
    pub batch: Pcg32,
}

impl RngStreams {
    /// Derives the three streams from a single user-facing `seed`.
    ///
    /// The seed is expanded through a `SplitMix64` (one draw per stream) so
    /// that neighbouring seeds such as 0, 1, 2 give thoroughly decorrelated
    /// starting points, and the three generators additionally use distinct
    /// stream ids 1, 2 and 3.
    pub fn from_seed(seed: u64) -> Self {
        let mut seeder = SplitMix64::new(seed);
        let init_seed = seeder.next_u64();
        let data_seed = seeder.next_u64();
        let batch_seed = seeder.next_u64();
        Self {
            init: Pcg32::new(init_seed, 1),
            data: Pcg32::new(data_seed, 2),
            batch: Pcg32::new(batch_seed, 3),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix_reference_values() {
        // Published reference: the widely circulated splitmix64.c output for
        // seed 0 (identical to Java's SplittableRandom mixing function). These
        // three values are authoritative and must never be "fixed" to match a
        // broken implementation.
        let mut published = SplitMix64::new(0);
        assert_eq!(published.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(published.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(published.next_u64(), 0x06C4_5D18_8009_454F);

        // Self-consistency pin: no published vector exists for seed 1234567,
        // so these were computed once from the (reference-verified above)
        // implementation and frozen. A change here means the stream moved and
        // previously trained runs are no longer reproducible.
        let mut rng = SplitMix64::new(1_234_567);
        assert_eq!(rng.next_u64(), 0x599E_D017_FB08_FC85);
        assert_eq!(rng.next_u64(), 0x2C73_F084_5854_0FA5);
        assert_eq!(rng.next_u64(), 0x883E_BCE5_A3F2_7C77);
    }

    #[test]
    fn pcg32_reference_values() {
        // Published reference: pcg32_demo with pcg32_srandom_r(42, 54), the
        // canonical PCG32 XSH-RR seeding demo. Authoritative — if this fails,
        // the seeding sequence in Pcg32::new is wrong.
        let mut rng = Pcg32::new(42, 54);
        let expected = [
            0xa15c_02b7_u32,
            0x7b47_f409,
            0xba1d_3330,
            0x83d2_f293,
            0xbfa4_784b,
            0xcbed_606e,
        ];
        for (k, &want) in expected.iter().enumerate() {
            let got = rng.next_u32();
            assert_eq!(got, want, "pcg32 output {k}: got {got:#010x}, want {want:#010x}");
        }
    }

    #[test]
    fn determinism() {
        let a = RngStreams::from_seed(7);
        let b = RngStreams::from_seed(7);
        let c = RngStreams::from_seed(8);

        // Same seed -> identical sequences on every stream.
        let mut a_init = a.init;
        let mut b_init = b.init;
        let mut a_data = a.data;
        let mut b_data = b.data;
        let mut a_batch = a.batch;
        let mut b_batch = b.batch;
        for k in 0..10 {
            assert_eq!(a_init.next_u64(), b_init.next_u64(), "init draw {k}");
            assert_eq!(a_data.next_u64(), b_data.next_u64(), "data draw {k}");
            assert_eq!(a_batch.next_u64(), b_batch.next_u64(), "batch draw {k}");
        }

        // The three streams of one seed are distinct from each other.
        let mut s_init = a.init;
        let mut s_data = a.data;
        let mut s_batch = a.batch;
        let init: Vec<u64> = (0..10).map(|_| s_init.next_u64()).collect();
        let data: Vec<u64> = (0..10).map(|_| s_data.next_u64()).collect();
        let batch: Vec<u64> = (0..10).map(|_| s_batch.next_u64()).collect();
        assert_ne!(init, data);
        assert_ne!(init, batch);
        assert_ne!(data, batch);

        // A different seed gives a different sequence.
        let mut c_init = c.init;
        let other: Vec<u64> = (0..10).map(|_| c_init.next_u64()).collect();
        assert_ne!(init, other);
    }

    #[test]
    fn uniform_range_and_mean() {
        let mut rng = Pcg32::new(2024, 11);
        let n: usize = 100_000;
        let mut sum = 0.0;
        for _ in 0..n {
            let x = rng.next_f64();
            assert!((0.0..1.0).contains(&x), "uniform sample out of range: {x}");
            sum += x;
        }
        let mean = sum / n as f64;
        assert!((mean - 0.5).abs() < 0.01, "uniform mean {mean} off 0.5");
    }

    #[test]
    fn normal_moments() {
        let mut rng = Pcg32::new(99, 5);
        let n: usize = 100_000;
        let samples: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let mean = samples.iter().sum::<f64>() / n as f64;
        let var = samples.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.02, "normal mean {mean} off 0");
        assert!((var - 1.0).abs() < 0.05, "normal variance {var} off 1");
    }

    #[test]
    fn shuffle_permutation() {
        let original: Vec<usize> = (0..100).collect();

        let mut a = original.clone();
        let mut rng_a = Pcg32::new(1, 1);
        rng_a.shuffle(&mut a);

        // Shuffling permutes: the multiset of elements is unchanged.
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, original);
        // ...and it actually moved things around.
        assert_ne!(a, original);

        // Deterministic for a fixed seed.
        let mut b = original.clone();
        let mut rng_b = Pcg32::new(1, 1);
        rng_b.shuffle(&mut b);
        assert_eq!(a, b);

        // Different seed -> different order.
        let mut c = original.clone();
        let mut rng_c = Pcg32::new(2, 1);
        rng_c.shuffle(&mut c);
        assert_ne!(a, c);
        let mut sorted_c = c.clone();
        sorted_c.sort_unstable();
        assert_eq!(sorted_c, original);
    }
}
