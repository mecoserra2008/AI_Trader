//! `atx-xsx run --manifest M.json --perms P --seed S [--start A] [--end E]`: replay the XSX multiverse (research only).
//!
//! Perm 0 (the actual signals) is always computed first: its daily (gross, funding, cost) series are written to
//! `<out>/actual.bin` (f32, n_spec x D x 3) with `<out>/actual.json` (per-spec mean names, turnover per rebalance, flat
//! share), and its cost series is the turnover-matched cost of the null. Perms [max(A, 1), E) are then replayed; the
//! per-spec annualised Sharpe of 4 variants (net_matched, net_matched_x1_5, net_literal, gross) x 2 segments (IS, HO)
//! is written to `<out>/stats_<A>_<E>.bin` (f32, perm x n_spec x 2 x 4, perm 0 included when A == 0).
//! With `--qmap Q.bin` (u8 window index per day, 255 = none) and `--nq W`, the per-window sum and sum of squares of the
//! turnover-matched daily net return are also written to `<out>/qstats_<A>_<E>.bin` (f32, perm x n_spec x W x 2), for
//! the stage-2 walk-forward refits.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use at_xsx::{Data, N_VAR, Sim, Spec, VARS, groups, read_f64, read_i32, read_u8, scores, spec_stats};
use serde_json::{Value, json};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn load(m: &Value) -> Result<Data> {
    let f = |k: &str| -> Result<String> { Ok(m["files"][k].as_str().with_context(|| format!("file {k}"))?.to_string()) };
    let u = |k: &str| -> Result<usize> { Ok(m[k].as_u64().with_context(|| k.to_string())? as usize) };
    let raw = read_i32(&f("specs")?)?;
    let specs: Vec<Spec> = raw
        .chunks_exact(9)
        .map(|r| Spec { sigdef: r[8] as usize, book: r[3] as u8, iv: r[4] == 1, reb: r[5] as u8, neut: r[6] as u8, rev: r[7] == 1 })
        .collect();
    let d = Data {
        b: u("B")?,
        k: u("K")?,
        s: u("S")?,
        n: u("N")?,
        d: u("D")?,
        btc: u("btc")?,
        min_names: u("min_names")?,
        sig: read_f64(&f("sig")?)?,
        sigma: read_f64(&f("sigma")?)?,
        beta: read_f64(&f("beta")?)?,
        sector: read_i32(&f("sector")?)?,
        cluster: read_i32(&f("cluster")?)?,
        slots: read_i32(&f("slots")?)?,
        ret: read_f64(&f("ret")?)?,
        fund: read_f64(&f("fund")?)?,
        cost: read_f64(&f("cost")?)?,
        day: read_i32(&f("day")?)?,
        is1d: read_u8(&f("is1d")?)?,
        is7d: read_u8(&f("is7d")?)?,
        seg: read_u8(&f("seg")?)?,
        specs,
    };
    if d.specs.len() != u("n_spec")? {
        bail!("spec table size");
    }
    d.check()?;
    Ok(d)
}

/// One full replay of every spec for permutation p. Calls `each(spec index, g, f, c, summary)`.
fn replay(dt: &Data, p: u64, seed: u64, mut each: impl FnMut(usize, &[f64], &[f64], &[f64], [f64; 3])) {
    let mut sc = vec![f64::NAN; dt.b * dt.k];
    let mut el = vec![false; dt.b * dt.k];
    let mut sim = Sim::new(dt.n);
    let (mut g, mut f, mut c) = (vec![0.0; dt.d], vec![0.0; dt.d], vec![0.0; dt.d]);
    for (sigdef, neut, idx) in groups(&dt.specs) {
        scores(dt, sigdef, neut, p, seed, &mut sc, &mut el);
        for i in idx {
            let s = sim.run(dt, &dt.specs[i], &sc, &el, &mut g, &mut f, &mut c);
            each(i, &g, &f, &c, s);
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) != Some("run") {
        bail!("usage: atx-xsx run --manifest M.json --perms P --seed S [--start A] [--end E]");
    }
    let mp = PathBuf::from(arg(&args, "--manifest").context("--manifest")?);
    let m: Value = serde_json::from_str(&std::fs::read_to_string(&mp)?)?;
    let perms: u64 = arg(&args, "--perms").context("--perms")?.parse()?;
    let seed: u64 = arg(&args, "--seed").context("--seed")?.parse()?;
    let start: u64 = arg(&args, "--start").map(|s| s.parse()).transpose()?.unwrap_or(0);
    let end: u64 = arg(&args, "--end").map(|s| s.parse()).transpose()?.unwrap_or(perms + 1).min(perms + 1);
    let out = PathBuf::from(m["out"].as_str().context("out")?);
    let qmap: Option<Vec<u8>> = arg(&args, "--qmap").map(|p| read_u8(&p)).transpose()?;
    let nq: usize = arg(&args, "--nq").map(|s| s.parse()).transpose()?.unwrap_or(0);
    let t0 = Instant::now();
    let dt = load(&m)?;
    let ns = dt.specs.len();
    let nd = dt.d;
    eprintln!("[xsx] loaded B {} K {} S {} N {} D {} specs {} in {:.1}s", dt.b, dt.k, dt.s, dt.n, nd, ns, t0.elapsed().as_secs_f64());
    // perm 0
    let mut c0 = vec![0.0; ns * nd];
    let mut actual = vec![0f32; ns * nd * 3];
    let mut summ = vec![[0.0; 3]; ns];
    let mut stats0 = vec![[[0f32; N_VAR]; 2]; ns];
    let mut buf = Vec::new();
    replay(&dt, 0, seed, |i, g, f, c, s| {
        c0[i * nd..(i + 1) * nd].copy_from_slice(c);
        for d in 0..nd {
            actual[(i * nd + d) * 3] = g[d] as f32;
            actual[(i * nd + d) * 3 + 1] = f[d] as f32;
            actual[(i * nd + d) * 3 + 2] = c[d] as f32;
        }
        summ[i] = s;
        stats0[i] = spec_stats(g, f, c, c, &dt.seg, &mut buf);
    });
    let t_perm = t0.elapsed().as_secs_f64();
    eprintln!("[xsx] perm 0 done at {t_perm:.1}s");
    if start == 0 {
        let mut fh = std::io::BufWriter::new(std::fs::File::create(out.join("actual.bin"))?);
        for x in &actual {
            fh.write_all(&x.to_le_bytes())?;
        }
        let js = json!({"vars": VARS, "cols": ["gross", "funding", "cost"], "n_spec": ns, "D": nd,
                        "summary_cols": ["mean_positions", "turnover_per_rebalance", "flat_share"], "summary": summ, "seed": seed});
        std::fs::write(out.join("actual.json"), serde_json::to_string(&js)?)?;
    }
    drop(actual);
    let path = out.join(format!("stats_{start}_{end}.bin"));
    let mut fh = std::io::BufWriter::new(std::fs::File::create(&path)?);
    let mut write = |st: &[[[f32; N_VAR]; 2]]| -> Result<()> {
        for s in st {
            for seg in s {
                for v in seg {
                    fh.write_all(&v.to_le_bytes())?;
                }
            }
        }
        fh.flush()?;
        Ok(())
    };
    if start == 0 {
        write(&stats0)?;
    }
    let mut qfh = match &qmap {
        Some(q) => {
            if q.len() != nd || nq == 0 || q.iter().any(|&x| x != 255 && x as usize >= nq) {
                bail!("--qmap must have one entry per day, values < --nq or 255");
            }
            Some(std::io::BufWriter::new(std::fs::File::create(out.join(format!("qstats_{start}_{end}.bin")))?))
        }
        None => None,
    };
    let mut qs = vec![0f32; ns * nq * 2];
    let qsum = |qs: &mut [f32], i: usize, g: &[f64], f: &[f64], c: &[f64]| {
        if let Some(q) = &qmap {
            let mut acc = vec![[0f64; 2]; nq];
            for d in 0..nd {
                if q[d] != 255 {
                    let x = g[d] + f[d] - c[d];
                    acc[q[d] as usize][0] += x;
                    acc[q[d] as usize][1] += x * x;
                }
            }
            for (w, a) in acc.iter().enumerate() {
                qs[(i * nq + w) * 2] = a[0] as f32;
                qs[(i * nq + w) * 2 + 1] = a[1] as f32;
            }
        }
    };
    let mut wq = |qs: &[f32]| -> Result<()> {
        if let Some(fh) = qfh.as_mut() {
            for v in qs {
                fh.write_all(&v.to_le_bytes())?;
            }
            fh.flush()?;
        }
        Ok(())
    };
    if start == 0 && qmap.is_some() {
        let a = std::fs::read(out.join("actual.bin"))?;
        let av: Vec<f32> = a.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        for i in 0..ns {
            let (mut g, mut f, mut c) = (vec![0.0; nd], vec![0.0; nd], vec![0.0; nd]);
            for d in 0..nd {
                g[d] = av[(i * nd + d) * 3] as f64;
                f[d] = av[(i * nd + d) * 3 + 1] as f64;
                c[d] = av[(i * nd + d) * 3 + 2] as f64;
            }
            qsum(&mut qs, i, &g, &f, &c);
        }
        wq(&qs)?;
    }
    let mut st = vec![[[0f32; N_VAR]; 2]; ns];
    for p in start.max(1)..end {
        let tp = Instant::now();
        replay(&dt, p, seed, |i, g, f, c, _| {
            let c0i = &c0[i * nd..(i + 1) * nd];
            st[i] = spec_stats(g, f, c, c0i, &dt.seg, &mut buf);
            qsum(&mut qs, i, g, f, c0i);
        });
        write(&st)?;
        wq(&qs)?;
        if p % 10 == 0 || p == start.max(1) {
            eprintln!("[xsx] perm {p} in {:.2}s (total {:.0}s)", tp.elapsed().as_secs_f64(), t0.elapsed().as_secs_f64());
        }
    }
    eprintln!("[xsx] done {} perms in {:.0}s -> {}", end.saturating_sub(start), t0.elapsed().as_secs_f64(), path.display());
    Ok(())
}
