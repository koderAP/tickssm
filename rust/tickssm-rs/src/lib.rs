//! Zero-dependency, zero-allocation O(1) streaming inference engine for TickSSM 3 & TickSSM-Nano.
//!
//! Hardware-level CPU optimizations (100% stable Rust, zero external crates):
//!   1. 4-row register-tiled ARMv8.2 `sdot` (via stable `core::arch::asm!`) for INT8 matvec
//!      (16 INT8 MACs/instruction, 4x fewer activation loads, zero heap allocations).
//!   2. 4-row register-tiled NEON `vfmaq_f32` for FP32 matvec.
//!   3. 4-wide NEON SIMD vectorized `fast_exp_neg_x4` + fused unit-DC-gain ZOH recurrence
//!      (`h_new = a * h + (1 - a) * (x_conv * B)` and `y += h_new * C` in `float32x4_t` regs).
//!   4. Portable auto-vectorized fallback on x86_64 (compiles cleanly with AVX2/AVX-512).

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const MAGIC: &[u8; 8] = b"TSSM0001";
const RMS_EPS: f32 = 1e-6;

#[inline(always)]
fn fast_exp_neg(x: f32) -> f32 {
    let xc = if x < -87.0 { -87.0 } else { x };
    const INV_LN2: f32 = 1.4426950408889634;
    const LN2: f32 = 0.6931471805599453;
    let k = (xc * INV_LN2 - 0.5).floor();
    let r = xc - k * LN2;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * 0.041666668)));
    let ki = (k as i32) + 127;
    if ki <= 0 {
        0.0
    } else {
        p * f32::from_bits((ki as u32) << 23)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fast_exp_neg_x4(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let xc = vmaxq_f32(x, vdupq_n_f32(-87.0));
    let inv_ln2 = vdupq_n_f32(1.4426950408889634);
    let ln2 = vdupq_n_f32(0.6931471805599453);
    let half = vdupq_n_f32(0.5);
    let k = vrndmq_f32(vsubq_f32(vmulq_f32(xc, inv_ln2), half));
    let r = vmlsq_f32(xc, k, ln2);
    // Degree-4 polynomial in Horner form via FMA
    let c4 = vdupq_n_f32(0.041666668);
    let c3 = vdupq_n_f32(0.16666667);
    let c2 = vdupq_n_f32(0.5);
    let one = vdupq_n_f32(1.0);
    let p = vfmaq_f32(c3, c4, r);
    let p = vfmaq_f32(c2, p, r);
    let p = vfmaq_f32(one, p, r);
    let p = vfmaq_f32(one, p, r);
    let ki = vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127));
    let ki_clamped = vmaxq_s32(ki, vdupq_n_s32(0));
    let pow2 = vreinterpretq_f32_u32(vshlq_n_u32(vreinterpretq_u32_s32(ki_clamped), 23));
    vmulq_f32(p, pow2)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot_s8(
    mut acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    core::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack),
    );
    acc
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn read_u32(r: &mut impl Read) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).expect("unexpected EOF reading u32");
    u32::from_le_bytes(b)
}

fn read_f32_vec(r: &mut impl Read, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes).expect("unexpected EOF reading f32 vec");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i8_vec(r: &mut impl Read, n: usize) -> Vec<i8> {
    let mut bytes = vec![0u8; n];
    r.read_exact(&mut bytes).expect("unexpected EOF reading i8 vec");
    bytes.into_iter().map(|u| u as i8).collect()
}

pub enum LinearWeights {
    Fp32(Vec<f32>),
    Int8 { scale: Vec<f32>, weight_q: Vec<i8> },
}

pub struct Linear {
    pub out_f: usize,
    pub in_f: usize,
    pub weights: LinearWeights,
    pub bias: Option<Vec<f32>>,
}

impl Linear {
    fn load(r: &mut impl Read, quant_int8: bool) -> Self {
        let out_f = read_u32(r) as usize;
        let in_f = read_u32(r) as usize;
        let has_bias = read_u32(r) != 0;
        let weights = if quant_int8 {
            let scale = read_f32_vec(r, out_f);
            let weight_q = read_i8_vec(r, out_f * in_f);
            LinearWeights::Int8 { scale, weight_q }
        } else {
            LinearWeights::Fp32(read_f32_vec(r, out_f * in_f))
        };
        let bias = if has_bias {
            Some(read_f32_vec(r, out_f))
        } else {
            None
        };
        Self { out_f, in_f, weights, bias }
    }

    #[inline(always)]
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_f);
        debug_assert_eq!(out.len(), self.out_f);
        let in_f = self.in_f;
        let out_f = self.out_f;
        match &self.weights {
            LinearWeights::Fp32(w) => {
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let chunks = in_f / 8;
                    let rem_start = chunks * 8;
                    let x_ptr = x.as_ptr();
                    let w_base = w.as_ptr();
                    let mut o = 0;
                    // 4-row register tiling: load x once for 4 output rows!
                    while o + 4 <= out_f {
                        let w0 = w_base.add(o * in_f);
                        let w1 = w_base.add((o + 1) * in_f);
                        let w2 = w_base.add((o + 2) * in_f);
                        let w3 = w_base.add((o + 3) * in_f);
                        let mut a0_lo = vdupq_n_f32(0.0);
                        let mut a0_hi = vdupq_n_f32(0.0);
                        let mut a1_lo = vdupq_n_f32(0.0);
                        let mut a1_hi = vdupq_n_f32(0.0);
                        let mut a2_lo = vdupq_n_f32(0.0);
                        let mut a2_hi = vdupq_n_f32(0.0);
                        let mut a3_lo = vdupq_n_f32(0.0);
                        let mut a3_hi = vdupq_n_f32(0.0);
                        for c in 0..chunks {
                            let i = c * 8;
                            let xv0 = vld1q_f32(x_ptr.add(i));
                            let xv1 = vld1q_f32(x_ptr.add(i + 4));
                            a0_lo = vfmaq_f32(a0_lo, vld1q_f32(w0.add(i)), xv0);
                            a0_hi = vfmaq_f32(a0_hi, vld1q_f32(w0.add(i + 4)), xv1);
                            a1_lo = vfmaq_f32(a1_lo, vld1q_f32(w1.add(i)), xv0);
                            a1_hi = vfmaq_f32(a1_hi, vld1q_f32(w1.add(i + 4)), xv1);
                            a2_lo = vfmaq_f32(a2_lo, vld1q_f32(w2.add(i)), xv0);
                            a2_hi = vfmaq_f32(a2_hi, vld1q_f32(w2.add(i + 4)), xv1);
                            a3_lo = vfmaq_f32(a3_lo, vld1q_f32(w3.add(i)), xv0);
                            a3_hi = vfmaq_f32(a3_hi, vld1q_f32(w3.add(i + 4)), xv1);
                        }
                        let mut s0 = vaddvq_f32(vaddq_f32(a0_lo, a0_hi));
                        let mut s1 = vaddvq_f32(vaddq_f32(a1_lo, a1_hi));
                        let mut s2 = vaddvq_f32(vaddq_f32(a2_lo, a2_hi));
                        let mut s3 = vaddvq_f32(vaddq_f32(a3_lo, a3_hi));
                        for i in rem_start..in_f {
                            let xv = *x_ptr.add(i);
                            s0 += *w0.add(i) * xv;
                            s1 += *w1.add(i) * xv;
                            s2 += *w2.add(i) * xv;
                            s3 += *w3.add(i) * xv;
                        }
                        if let Some(b) = &self.bias {
                            s0 += *b.get_unchecked(o);
                            s1 += *b.get_unchecked(o + 1);
                            s2 += *b.get_unchecked(o + 2);
                            s3 += *b.get_unchecked(o + 3);
                        }
                        *out.get_unchecked_mut(o) = s0;
                        *out.get_unchecked_mut(o + 1) = s1;
                        *out.get_unchecked_mut(o + 2) = s2;
                        *out.get_unchecked_mut(o + 3) = s3;
                        o += 4;
                    }
                    while o < out_f {
                        let w0 = w_base.add(o * in_f);
                        let mut a0 = vdupq_n_f32(0.0);
                        let mut a1 = vdupq_n_f32(0.0);
                        for c in 0..chunks {
                            let i = c * 8;
                            a0 = vfmaq_f32(a0, vld1q_f32(w0.add(i)), vld1q_f32(x_ptr.add(i)));
                            a1 = vfmaq_f32(a1, vld1q_f32(w0.add(i + 4)), vld1q_f32(x_ptr.add(i + 4)));
                        }
                        let mut s0 = vaddvq_f32(vaddq_f32(a0, a1));
                        for i in rem_start..in_f {
                            s0 += *w0.add(i) * *x_ptr.add(i);
                        }
                        if let Some(b) = &self.bias {
                            s0 += *b.get_unchecked(o);
                        }
                        *out.get_unchecked_mut(o) = s0;
                        o += 1;
                    }
                    return;
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let chunks = in_f / 8;
                    let rem_start = chunks * 8;
                    for o in 0..out_f {
                        let row = &w[o * in_f..(o + 1) * in_f];
                        let mut acc = 0.0f32;
                        for c in 0..chunks {
                            let i = c * 8;
                            acc += row[i] * x[i] + row[i + 1] * x[i + 1]
                                + row[i + 2] * x[i + 2] + row[i + 3] * x[i + 3]
                                + row[i + 4] * x[i + 4] + row[i + 5] * x[i + 5]
                                + row[i + 6] * x[i + 6] + row[i + 7] * x[i + 7];
                        }
                        for i in rem_start..in_f {
                            acc += row[i] * x[i];
                        }
                        if let Some(b) = &self.bias {
                            acc += b[o];
                        }
                        out[o] = acc;
                    }
                }
            }
            LinearWeights::Int8 { scale, weight_q } => {
                // Dynamic per-vector symmetric INT8 quantization of x (stack buffer, zero alloc)
                let mut x_max = 1e-8f32;
                for &v in x {
                    let av = v.abs();
                    if av > x_max {
                        x_max = av;
                    }
                }
                let x_scale = x_max / 127.0;
                let inv_x_scale = 127.0 / x_max;
                let mut xq = [0i8; 1024];
                for i in 0..in_f {
                    xq[i] = (x[i] * inv_x_scale).round().clamp(-127.0, 127.0) as i8;
                }

                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let chunks = in_f / 16;
                    let rem_start = chunks * 16;
                    let xq_ptr = xq.as_ptr();
                    let w_base = weight_q.as_ptr();
                    let mut o = 0;
                    // 4-row register-tiled ARMv8.2 `sdot` (16 INT8 MACs/instruction!)
                    while o + 4 <= out_f {
                        let w0 = w_base.add(o * in_f);
                        let w1 = w_base.add((o + 1) * in_f);
                        let w2 = w_base.add((o + 2) * in_f);
                        let w3 = w_base.add((o + 3) * in_f);
                        let mut a0 = vdupq_n_s32(0);
                        let mut a1 = vdupq_n_s32(0);
                        let mut a2 = vdupq_n_s32(0);
                        let mut a3 = vdupq_n_s32(0);
                        for c in 0..chunks {
                            let i = c * 16;
                            let xv = vld1q_s8(xq_ptr.add(i));
                            a0 = sdot_s8(a0, vld1q_s8(w0.add(i)), xv);
                            a1 = sdot_s8(a1, vld1q_s8(w1.add(i)), xv);
                            a2 = sdot_s8(a2, vld1q_s8(w2.add(i)), xv);
                            a3 = sdot_s8(a3, vld1q_s8(w3.add(i)), xv);
                        }
                        let mut i0 = vaddvq_s32(a0);
                        let mut i1 = vaddvq_s32(a1);
                        let mut i2 = vaddvq_s32(a2);
                        let mut i3 = vaddvq_s32(a3);
                        for i in rem_start..in_f {
                            let xv = *xq_ptr.add(i) as i32;
                            i0 += (*w0.add(i) as i32) * xv;
                            i1 += (*w1.add(i) as i32) * xv;
                            i2 += (*w2.add(i) as i32) * xv;
                            i3 += (*w3.add(i) as i32) * xv;
                        }
                        let mut s0 = (i0 as f32) * (*scale.get_unchecked(o) * x_scale);
                        let mut s1 = (i1 as f32) * (*scale.get_unchecked(o + 1) * x_scale);
                        let mut s2 = (i2 as f32) * (*scale.get_unchecked(o + 2) * x_scale);
                        let mut s3 = (i3 as f32) * (*scale.get_unchecked(o + 3) * x_scale);
                        if let Some(b) = &self.bias {
                            s0 += *b.get_unchecked(o);
                            s1 += *b.get_unchecked(o + 1);
                            s2 += *b.get_unchecked(o + 2);
                            s3 += *b.get_unchecked(o + 3);
                        }
                        *out.get_unchecked_mut(o) = s0;
                        *out.get_unchecked_mut(o + 1) = s1;
                        *out.get_unchecked_mut(o + 2) = s2;
                        *out.get_unchecked_mut(o + 3) = s3;
                        o += 4;
                    }
                    while o < out_f {
                        let w0 = w_base.add(o * in_f);
                        let mut a0 = vdupq_n_s32(0);
                        for c in 0..chunks {
                            let i = c * 16;
                            a0 = sdot_s8(a0, vld1q_s8(w0.add(i)), vld1q_s8(xq_ptr.add(i)));
                        }
                        let mut isum = vaddvq_s32(a0);
                        for i in rem_start..in_f {
                            isum += (*w0.add(i) as i32) * (*xq_ptr.add(i) as i32);
                        }
                        let mut acc = (isum as f32) * (*scale.get_unchecked(o) * x_scale);
                        if let Some(b) = &self.bias {
                            acc += *b.get_unchecked(o);
                        }
                        *out.get_unchecked_mut(o) = acc;
                        o += 1;
                    }
                    return;
                }
                #[cfg(not(target_arch = "aarch64"))]
                for o in 0..out_f {
                    let row = &weight_q[o * in_f..(o + 1) * in_f];
                    let mut isum = 0i32;
                    for i in 0..in_f {
                        isum += (row[i] as i32) * (xq[i] as i32);
                    }
                    let mut acc = (isum as f32) * (scale[o] * x_scale);
                    if let Some(b) = &self.bias {
                        acc += b[o];
                    }
                    out[o] = acc;
                }
            }
        }
    }
}

pub struct SSMBlock {
    pub norm_w: Vec<f32>,
    pub in_proj: Linear,
    pub conv_w: Vec<f32>, // (d_inner, d_conv)
    pub conv_b: Vec<f32>, // (d_inner)
    pub dt_proj: Linear,
    pub time_w: Vec<f32>, // (d_inner)
    pub b_proj: Linear,
    pub c_proj: Linear,
    pub a_exp: Vec<f32>,  // precomputed exp(A_log), (d_inner, d_state)
    pub d_skip: Vec<f32>, // (d_inner)
    pub out_proj: Linear,
}

pub struct DecisionHead {
    pub n_bins: usize,
    pub anchor: bool,
    pub bin_widths: Vec<f32>,
    pub fc1: Linear,
    pub fc2: Linear,
}

pub struct TickSSMConfig {
    pub quant_int8: bool,
    pub in_features: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub d_state: usize,
    pub d_conv: usize,
    pub d_inner: usize,
    pub n_bins: usize,
    pub anchor: bool,
}

pub struct TickSSMModel {
    pub cfg: TickSSMConfig,
    pub input_fc1: Linear,
    pub input_fc2: Linear,
    pub layers: Vec<SSMBlock>,
    pub final_norm_w: Vec<f32>,
    pub decision: Option<DecisionHead>,
}

pub struct Forecast {
    pub rv_bps: Vec<f32>,
    pub ret_bps: Vec<f32>,
    pub event_count: Vec<f32>,
    pub ofi: Vec<f32>,
    pub jump_prob: Vec<f32>,
}

/// Pre-allocated streaming state & scratchpad: ZERO heap allocations per `step()`.
pub struct TickSSMState {
    pub h_ssm: Vec<Vec<f32>>,    // [n_layers][d_inner * d_state]
    pub conv_buf: Vec<Vec<f32>>, // [n_layers][d_inner * (d_conv - 1)]
    cur: Vec<f32>,
    tmp_m: Vec<f32>,
    x_norm: Vec<f32>,
    in_xz: Vec<f32>,
    x_conv: Vec<f32>,
    dt_eff: Vec<f32>,
    b_t: Vec<f32>,
    c_t: Vec<f32>,
    y_inner: Vec<f32>,
    dec_h: Vec<f32>,
    dec_raw: Vec<f32>,
}

impl TickSSMModel {
    pub fn load<P: AsRef<Path>>(path: P) -> Self {
        let mut r = BufReader::new(File::open(path).expect("failed to open .tssm file"));
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).expect("failed to read magic");
        assert_eq!(&magic, MAGIC, "invalid .tssm magic header");

        let quant_int8 = read_u32(&mut r) != 0;
        let in_features = read_u32(&mut r) as usize;
        let d_model = read_u32(&mut r) as usize;
        let n_layers = read_u32(&mut r) as usize;
        let d_state = read_u32(&mut r) as usize;
        let d_conv = read_u32(&mut r) as usize;
        let d_inner = read_u32(&mut r) as usize;
        let n_bins = read_u32(&mut r) as usize;
        let anchor = read_u32(&mut r) != 0;
        let _reserved = read_u32(&mut r);

        let cfg = TickSSMConfig {
            quant_int8,
            in_features,
            d_model,
            n_layers,
            d_state,
            d_conv,
            d_inner,
            n_bins,
            anchor,
        };

        let input_fc1 = Linear::load(&mut r, quant_int8);
        let input_fc2 = Linear::load(&mut r, quant_int8);

        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(SSMBlock {
                norm_w: read_f32_vec(&mut r, d_model),
                in_proj: Linear::load(&mut r, quant_int8),
                conv_w: read_f32_vec(&mut r, d_inner * d_conv),
                conv_b: read_f32_vec(&mut r, d_inner),
                dt_proj: Linear::load(&mut r, quant_int8),
                time_w: read_f32_vec(&mut r, d_inner),
                b_proj: Linear::load(&mut r, quant_int8),
                c_proj: Linear::load(&mut r, quant_int8),
                a_exp: read_f32_vec(&mut r, d_inner * d_state),
                d_skip: read_f32_vec(&mut r, d_inner),
                out_proj: Linear::load(&mut r, quant_int8),
            });
        }
        let final_norm_w = read_f32_vec(&mut r, d_model);
        let decision = if n_bins > 0 {
            Some(DecisionHead {
                n_bins,
                anchor,
                bin_widths: read_f32_vec(&mut r, n_bins),
                fc1: Linear::load(&mut r, quant_int8),
                fc2: Linear::load(&mut r, quant_int8),
            })
        } else {
            None
        };

        Self {
            cfg,
            input_fc1,
            input_fc2,
            layers,
            final_norm_w,
            decision,
        }
    }

    pub fn init_state(&self) -> TickSSMState {
        let c = &self.cfg;
        TickSSMState {
            h_ssm: (0..c.n_layers).map(|_| vec![0.0; c.d_inner * c.d_state]).collect(),
            conv_buf: (0..c.n_layers).map(|_| vec![0.0; c.d_inner * (c.d_conv - 1)]).collect(),
            cur: vec![0.0; c.d_model],
            tmp_m: vec![0.0; c.d_model],
            x_norm: vec![0.0; c.d_model],
            in_xz: vec![0.0; 2 * c.d_inner],
            x_conv: vec![0.0; c.d_inner],
            dt_eff: vec![0.0; c.d_inner],
            b_t: vec![0.0; c.d_state],
            c_t: vec![0.0; c.d_state],
            y_inner: vec![0.0; c.d_inner],
            dec_h: vec![0.0; c.d_model],
            dec_raw: vec![0.0; c.n_bins * 5],
        }
    }

    pub fn state_bytes_fp32(&self) -> usize {
        let c = &self.cfg;
        c.n_layers * (c.d_inner * c.d_state + c.d_inner * (c.d_conv - 1)) * 4
    }

    #[inline(always)]
    fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32]) {
        let mut ss = 0.0f32;
        for &v in x {
            ss += v * v;
        }
        let inv = 1.0 / (ss / (x.len() as f32) + RMS_EPS).sqrt();
        for i in 0..x.len() {
            out[i] = x[i] * inv * w[i];
        }
    }

    /// Exact O(1) single-event streaming step (zero heap allocations, SIMD ZOH recurrence).
    pub fn step<'a>(&self, x_t: &[f32], log_dt: f32, st: &'a mut TickSSMState) -> &'a [f32] {
        let c = &self.cfg;
        self.input_fc1.matvec(x_t, &mut st.tmp_m);
        for v in st.tmp_m.iter_mut() {
            *v = silu(*v);
        }
        self.input_fc2.matvec(&st.tmp_m, &mut st.cur);

        let cm1 = c.d_conv - 1;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            Self::rms_norm(&st.cur, &layer.norm_w, &mut st.x_norm);
            layer.in_proj.matvec(&st.x_norm, &mut st.in_xz);

            let (x_branch, z) = st.in_xz.split_at(c.d_inner);
            let cbuf = &mut st.conv_buf[l_idx];
            for d in 0..c.d_inner {
                let w_off = d * c.d_conv;
                let b_off = d * cm1;
                let mut acc = layer.conv_b[d];
                for k in 0..cm1 {
                    acc += cbuf[b_off + k] * layer.conv_w[w_off + k];
                }
                acc += x_branch[d] * layer.conv_w[w_off + cm1];
                for k in 0..(cm1 - 1) {
                    cbuf[b_off + k] = cbuf[b_off + k + 1];
                }
                cbuf[b_off + cm1 - 1] = x_branch[d];
                st.x_conv[d] = silu(acc);
            }

            layer.dt_proj.matvec(&st.x_conv, &mut st.dt_eff);
            for d in 0..c.d_inner {
                st.dt_eff[d] = softplus(st.dt_eff[d] + layer.time_w[d] * log_dt);
            }
            layer.b_proj.matvec(&st.x_conv, &mut st.b_t);
            layer.c_proj.matvec(&st.x_conv, &mut st.c_t);

            let h_layer = &mut st.h_ssm[l_idx];
            #[cfg(target_arch = "aarch64")]
            if c.d_state % 4 == 0 {
                unsafe {
                    use std::arch::aarch64::*;
                    let n_vec = c.d_state / 4;
                    let one_v = vdupq_n_f32(1.0);
                    let b_ptr = st.b_t.as_ptr();
                    let c_ptr = st.c_t.as_ptr();
                    let a_base = layer.a_exp.as_ptr();
                    let h_base = h_layer.as_mut_ptr();
                    for d in 0..c.d_inner {
                        let neg_dt = vdupq_n_f32(-st.dt_eff[d]);
                        let xc_v = vdupq_n_f32(st.x_conv[d]);
                        let off = d * c.d_state;
                        let mut y_v = vdupq_n_f32(0.0);
                        for nv in 0..n_vec {
                            let j = nv * 4;
                            let av = fast_exp_neg_x4(vmulq_f32(neg_dt, vld1q_f32(a_base.add(off + j))));
                            let hv = vld1q_f32(h_base.add(off + j));
                            let bv = vmulq_f32(xc_v, vld1q_f32(b_ptr.add(j)));
                            let one_m_a = vsubq_f32(one_v, av);
                            let h_new = vfmaq_f32(vmulq_f32(av, hv), one_m_a, bv);
                            vst1q_f32(h_base.add(off + j), h_new);
                            y_v = vfmaq_f32(y_v, h_new, vld1q_f32(c_ptr.add(j)));
                        }
                        let y_acc = vaddvq_f32(y_v) + st.x_conv[d] * layer.d_skip[d];
                        st.y_inner[d] = y_acc * silu(z[d]);
                    }
                }
            } else {
                for d in 0..c.d_inner {
                    let dt_d = st.dt_eff[d];
                    let xc_d = st.x_conv[d];
                    let off = d * c.d_state;
                    let mut y_acc = xc_d * layer.d_skip[d];
                    for n in 0..c.d_state {
                        let a_dn = fast_exp_neg(-dt_d * layer.a_exp[off + n]);
                        let h_new = a_dn * h_layer[off + n] + (1.0 - a_dn) * (xc_d * st.b_t[n]);
                        h_layer[off + n] = h_new;
                        y_acc += h_new * st.c_t[n];
                    }
                    st.y_inner[d] = y_acc * silu(z[d]);
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for d in 0..c.d_inner {
                let dt_d = st.dt_eff[d];
                let xc_d = st.x_conv[d];
                let off = d * c.d_state;
                let mut y_acc = xc_d * layer.d_skip[d];
                for n in 0..c.d_state {
                    let a_dn = fast_exp_neg(-dt_d * layer.a_exp[off + n]);
                    let h_new = a_dn * h_layer[off + n] + (1.0 - a_dn) * (xc_d * st.b_t[n]);
                    h_layer[off + n] = h_new;
                    y_acc += h_new * st.c_t[n];
                }
                st.y_inner[d] = y_acc * silu(z[d]);
            }

            layer.out_proj.matvec(&st.y_inner, &mut st.tmp_m);
            for m in 0..c.d_model {
                st.cur[m] += st.tmp_m[m];
            }
        }

        Self::rms_norm(&st.cur, &self.final_norm_w, &mut st.tmp_m);
        &st.tmp_m
    }

    pub fn forecast(&self, st: &mut TickSSMState, vol_300s: f32, rate_300s: f32, out: &mut Forecast) {
        let dec = self.decision.as_ref().expect("model has no DecisionHead");
        dec.fc1.matvec(&st.tmp_m, &mut st.dec_h);
        for v in st.dec_h.iter_mut() {
            *v = silu(*v);
        }
        dec.fc2.matvec(&st.dec_h, &mut st.dec_raw);

        let vol = vol_300s.max(1e-3);
        let rate = rate_300s.max(1e-3);
        let mut cum_var = 0.0f32;
        let mut cum_ret = 0.0f32;
        let mut cum_cnt = 0.0f32;
        let mut cum_signed = 0.0f32;

        for b in 0..dec.n_bins {
            let r0 = st.dec_raw[b * 5];
            let r1 = st.dec_raw[b * 5 + 1];
            let r2 = st.dec_raw[b * 5 + 2];
            let r3 = st.dec_raw[b * 5 + 3];
            let r4 = st.dec_raw[b * 5 + 4];
            let w = dec.bin_widths[b];

            if dec.anchor {
                let unit_v = (1.5 * r0.tanh()).exp();
                cum_var += unit_v * w;
                out.rv_bps[b] = vol * (cum_var / 300.0).sqrt();

                let unit_c = (1.5 * r2.tanh()).exp();
                let c_inc = rate * unit_c * w;
                cum_cnt += c_inc;
                cum_signed += r3.tanh() * c_inc;
            } else {
                cum_var += softplus(r0) + 1e-4;
                out.rv_bps[b] = cum_var.sqrt();

                let c_inc = softplus(r2) + 1e-4;
                cum_cnt += c_inc;
                cum_signed += r3.tanh() * c_inc;
            }
            cum_ret += r1;
            out.ret_bps[b] = cum_ret;
            out.event_count[b] = cum_cnt;
            out.ofi[b] = cum_signed / cum_cnt.max(1e-3);
            out.jump_prob[b] = sigmoid(r4);
        }
    }

    pub fn alloc_forecast(&self) -> Forecast {
        let nb = self.cfg.n_bins;
        Forecast {
            rv_bps: vec![0.0; nb],
            ret_bps: vec![0.0; nb],
            event_count: vec![0.0; nb],
            ofi: vec![0.0; nb],
            jump_prob: vec![0.0; nb],
        }
    }
}
