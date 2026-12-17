//! CLI verifier & microsecond latency benchmark for tickssm-rs.

use std::env;
use std::fs::File;
use std::io::{BufReader, Read};
use std::time::Instant;

use tickssm_rs::TickSSMModel;

fn read_u32(r: &mut impl Read) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    u32::from_le_bytes(b)
}

fn read_f32(r: &mut impl Read) -> f32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    f32::from_le_bytes(b)
}

fn read_f32_vec(r: &mut impl Read, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes).unwrap();
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: tickssm-rs <model.tssm> [--verify <model.ref.bin>] [--iters N]");
        std::process::exit(1);
    }
    let model_path = &args[1];
    let mut verify_path: Option<String> = None;
    let mut iters: usize = 2000;
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--verify" && i + 1 < args.len() {
            verify_path = Some(args[i + 1].clone());
            i += 2;
        } else if args[i] == "--iters" && i + 1 < args.len() {
            iters = args[i + 1].parse().unwrap();
            i += 2;
        } else {
            i += 1;
        }
    }

    let model = TickSSMModel::load(model_path);
    let c = &model.cfg;
    println!(
        "Loaded {} | quant={} | d_model={} layers={} d_state={} in={} | state={:.1} KB (FP32) / {:.1} KB (FP16)",
        model_path,
        if c.quant_int8 { "INT8" } else { "FP32" },
        c.d_model,
        c.n_layers,
        c.d_state,
        c.in_features,
        model.state_bytes_fp32() as f64 / 1024.0,
        model.state_bytes_fp32() as f64 / 2048.0,
    );

    if let Some(ref vpath) = verify_path {
        let mut r = BufReader::new(File::open(vpath).expect("failed to open ref.bin"));
        let n_steps = read_u32(&mut r) as usize;
        let vol = read_f32(&mut r);
        let rate = read_f32(&mut r);
        let xs = read_f32_vec(&mut r, n_steps * c.in_features);
        let dts = read_f32_vec(&mut r, n_steps);
        let ref_h = read_f32_vec(&mut r, c.d_model);
        let mut st = model.init_state();
        let mut fc = model.alloc_forecast();
        let mut last_h = vec![0.0f32; c.d_model];
        for t in 0..n_steps {
            let x_slice = &xs[t * c.in_features..(t + 1) * c.in_features];
            let h = model.step(x_slice, dts[t], &mut st);
            last_h.copy_from_slice(h);
        }
        if c.n_bins > 0 {
            model.forecast(&mut st, vol, rate, &mut fc);
        }
        let mut max_err = 0.0f32;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for k in 0..c.d_model {
            let e = (last_h[k] - ref_h[k]).abs();
            if e > max_err {
                max_err = e;
            }
            dot += (last_h[k] as f64) * (ref_h[k] as f64);
            na += (last_h[k] as f64).powi(2);
            nb += (ref_h[k] as f64).powi(2);
        }
        let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
        println!("Verify vs PyTorch ({} steps): h_max_err={:.2e} | h_cosine={:.6}", n_steps, max_err, cos);
        if c.n_bins > 0 {
            let ref_rv = read_f32_vec(&mut r, c.n_bins);
            let mut rv_err = 0.0f32;
            for b in 0..c.n_bins {
                rv_err = rv_err.max((fc.rv_bps[b] - ref_rv[b]).abs());
            }
            println!("  DecisionHead RV max_err={:.2e} bps | rv_60s: rust={:.3} vs torch={:.3}", rv_err, fc.rv_bps[3], ref_rv[3]);
        }
    }

    // Live O(1) latency benchmark (zero allocations per tick)
    let mut st = model.init_state();
    let mut fc = model.alloc_forecast();
    let x_in = vec![0.15f32; c.in_features];
    for _ in 0..100 {
        model.step(&x_in, 0.1, &mut st);
        if c.n_bins > 0 {
            model.forecast(&mut st, 10.0, 5.0, &mut fc);
        }
    }
    let mut samples_ns = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        model.step(&x_in, 0.1, &mut st);
        if c.n_bins > 0 {
            model.forecast(&mut st, 10.0, 5.0, &mut fc);
        }
        samples_ns.push(t0.elapsed().as_nanos() as f64);
    }
    samples_ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = samples_ns[iters / 2] / 1000.0;
    let p95 = samples_ns[(iters * 95) / 100] / 1000.0;
    let p99 = samples_ns[(iters * 99) / 100] / 1000.0;
    println!(
        "Latency (step + DecisionHead, B=1, single thread): p50={:.2} us | p95={:.2} us | p99={:.2} us | {:.0} ticks/sec",
        p50,
        p95,
        p99,
        1_000_000.0 / p50
    );
}
