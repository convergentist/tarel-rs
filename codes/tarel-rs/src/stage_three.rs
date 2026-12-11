//! Stage-3 orchestration: per-bucket RQA scalars + Stationarity Score.
//!
//! Per `engineering_proposal.md` Part I (Stage 3):
//!
//! 1. Compute the six RQA scalars (RR, DET, LAM, L_max, TT, ENTR) per
//!    bucket using the headline RR=5% threshold computed in Stage 2.
//! 2. Persist them as JSONL at
//!    `runs/<seed>/stage_one/recurrence/<cell>/<clock>/rqa_scalars.jsonl`.
//! 3. Run the three Stage-1 statistical tests:
//!    - KS distance over successive session distributions per (clock, scalar).
//!    - Hierarchical: share of variance between sessions within the cell
//!      (one-way ANOVA eta squared) per (clock, scalar).
//!    - Hill tail-index per (clock, scalar) — gracefully degrades to
//!      `InsufficientData` for cells with fewer than 200 buckets per scalar.
//! 4. Compose the per-cell raw component values and combine into the
//!    per-cell Stationarity Score with the locked
//!    [`StationarityScoreSpec`] weights `[0.4, 0.3, 0.3]`.
//!
//! Sessions are the spec's fixed windows anchored to the UTC epoch, the
//! same grouping the KS component uses. A higher eta squared means session
//! means differ more, i.e. less stationary. Rank normalisation across
//! cells happens in Stage 5.

use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use takens_rp::bucketer::{Bucket, Clock};
use takens_rp::distance::{combine, compute_subspace_distances_with_metric, DistanceMetric};
use takens_rp::represent::vectorize_with_baseline;
use takens_rp::rqa::{compute as rqa_compute, RqaConfig, RqaMetrics};

use takens_stats::{
    HillEstimate, HillError,
    StationarityScore,
    compute_stationarity_score,
    hierarchical::HierarchicalVarianceRatio,
    hill::hill_estimate,
    ks::ks_session_pair_series_with_window,
    score::{ComponentKind, RawScalar},
    spec::StationarityScoreSpec,
};

use crate::cell::CellId;
use crate::layout::RunLayout;
use crate::recurrence::{HEADLINE_RR, TARGET_RR_MAX_ITERS, TARGET_RR_TOL};

/// Locked Stage-3 RQA threshold: use the headline RR=5% RP for stat work.
pub const STATS_RR_TARGET: f64 = HEADLINE_RR;

/// Names of the six RQA scalars (in the order serialised below).
pub const RQA_SCALAR_NAMES: [&str; 6] = ["rr", "det", "lam", "l_max", "tt", "entr"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RqaScalarRecord {
    pub idx: usize,
    pub window: u64,
    pub idx_in_window: usize,
    pub first_ts_ns: u64,
    pub last_ts_ns: u64,
    pub rr: f64,
    pub det: f64,
    pub lam: f64,
    pub l_max: usize,
    pub tt: f64,
    pub entr: f64,
}

impl RqaScalarRecord {
    fn from_metrics(idx: usize, bucket: &Bucket, m: &RqaMetrics) -> Self {
        Self {
            idx,
            window: bucket.window.0,
            idx_in_window: bucket.idx_in_window,
            first_ts_ns: bucket.snapshots.first().map(|s| s.timestamp_ns).unwrap_or(0),
            last_ts_ns: bucket.snapshots.last().map(|s| s.timestamp_ns).unwrap_or(0),
            rr: m.rr,
            det: m.det,
            lam: m.lam,
            l_max: m.l_max,
            tt: m.tt,
            entr: m.entr,
        }
    }

    fn scalar_value(&self, name: &str) -> f64 {
        match name {
            "rr" => self.rr,
            "det" => self.det,
            "lam" => self.lam,
            "l_max" => self.l_max as f64,
            "tt" => self.tt,
            "entr" => self.entr,
            _ => f64::NAN,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PerScalarKsSeries {
    pub scalar: String,
    pub series: Vec<KsSeriesEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct KsSeriesEntry {
    pub session_a: u64,
    pub session_b: u64,
    pub d: f64,
    pub n_a: usize,
    pub n_b: usize,
    pub d_ci_lo: f64,
    pub d_ci_hi: f64,
    pub bootstrap_b: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PerScalarHill {
    pub scalar: String,
    /// `Some(...)` when n ≥ MIN_N; otherwise `None` and `error` carries
    /// the human-readable reason.
    pub estimate: Option<HillEstimate>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PerScalarHierarchical {
    pub scalar: String,
    /// Grouping factor of the ANOVA decomposition.
    pub grouping: String,
    pub ratio: HierarchicalVarianceRatio,
    /// `SS_between / SS_total`: the score's raw hierarchical value.
    pub eta_squared: f64,
    /// `true` when fewer than two sessions hold data or the scalar has no
    /// variance; no raw value is emitted then.
    pub degenerate: bool,
}

/// Grouping label written into `hierarchical.json`.
pub const HIERARCHICAL_GROUPING: &str = "session";

/// One-way ANOVA of `(session, value)` pairs. Sums run in session order,
/// so the result is bitwise reproducible.
pub fn session_anova(obs: &[(u64, f64)]) -> HierarchicalVarianceRatio {
    use std::collections::BTreeMap;
    let mut by: BTreeMap<u64, (f64, usize)> = BTreeMap::new();
    for &(g, v) in obs {
        let e = by.entry(g).or_insert((0.0, 0));
        e.0 += v;
        e.1 += 1;
    }
    let n_groups = by.len();
    let n_total = obs.len();
    if n_total == 0 {
        return HierarchicalVarianceRatio {
            between_ms: 0.0,
            within_ms: 0.0,
            within_over_between: 0.0,
            n_groups,
            n_total,
        };
    }
    let grand = obs.iter().map(|o| o.1).sum::<f64>() / n_total as f64;
    let means: BTreeMap<u64, f64> = by.iter().map(|(g, (s, n))| (*g, s / *n as f64)).collect();
    let ss_between: f64 = by.iter().map(|(g, (_, n))| (means[g] - grand).powi(2) * *n as f64).sum();
    let ss_within: f64 = obs.iter().map(|(g, v)| (v - means[g]).powi(2)).sum();
    let between_ms = if n_groups > 1 { ss_between / (n_groups - 1) as f64 } else { 0.0 };
    let within_ms = if n_total > n_groups { ss_within / (n_total - n_groups) as f64 } else { 0.0 };
    let within_over_between = if between_ms <= 0.0 {
        if within_ms == 0.0 { 0.0 } else { f64::INFINITY }
    } else {
        within_ms / between_ms
    };
    HierarchicalVarianceRatio { between_ms, within_ms, within_over_between, n_groups, n_total }
}

/// Share of the total sum of squares that lies between groups.
/// `NaN` when the total sum of squares is zero.
pub fn eta_squared(r: &HierarchicalVarianceRatio) -> f64 {
    let ss_between = r.between_ms * r.n_groups.saturating_sub(1) as f64;
    let ss_within = r.within_ms * r.n_total.saturating_sub(r.n_groups) as f64;
    let ss_total = ss_between + ss_within;
    if ss_total > 0.0 { ss_between / ss_total } else { f64::NAN }
}

#[derive(Debug, Clone, Serialize)]
pub struct StageThreeOutcome {
    pub cell: CellId,
    pub clock: String,
    pub n_buckets_in: usize,
    pub n_processed: usize,
    pub n_skipped: usize,
    pub written: Vec<PathBuf>,
    pub raw_scalars: Vec<RawScalar>,
}

/// Compute per-bucket RQA scalars from a list of buckets and persist as JSONL.
pub fn compute_and_write_rqa_scalars(
    layout: &RunLayout,
    cell: &CellId,
    clock: Clock,
    buckets: &[Bucket],
    metric: DistanceMetric,
    alpha: f64,
) -> Result<Vec<RqaScalarRecord>> {
    let dir = layout.stage_three_dir(cell, clock.as_str());
    std::fs::create_dir_all(&dir)?;
    let path = layout.rqa_scalars_path(cell, clock.as_str());
    let mut writer = std::io::BufWriter::new(
        std::fs::File::create(&path)
            .with_context(|| format!("create {}", path.display()))?,
    );
    use std::io::Write;

    let cfg = RqaConfig::default();
    let mut records: Vec<RqaScalarRecord> = Vec::new();

    for (idx, bucket) in buckets.iter().enumerate() {
        if bucket.dropped_below_min { continue; }
        let baseline = match bucket.baseline {
            Some(b) => b,
            None => continue,
        };
        let vectors = match vectorize_with_baseline(&bucket.snapshots, baseline) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if vectors.len() < 2 { continue; }

        let (d_p, d_v) = compute_subspace_distances_with_metric(&vectors, metric)?;
        let dp = combine(&d_p, &d_v, alpha)?;
        let out = dp.threshold_to_target_rr(STATS_RR_TARGET, TARGET_RR_TOL, TARGET_RR_MAX_ITERS);
        let rqa = match rqa_compute(&out.plot, &cfg) {
            Some(m) => m,
            None => continue,
        };

        let record = RqaScalarRecord::from_metrics(idx, bucket, &rqa);
        let line = serde_json::to_string(&record)?;
        writeln!(writer, "{line}")?;
        records.push(record);
    }

    writer.flush()?;
    Ok(records)
}

/// Run the per-cell Stage-3 statistical tests against an already-computed
/// list of RQA scalar records. Persists per-(scalar) artifacts under
/// `runs/<seed>/stage_one/recurrence/<cell>/<clock>/`.
pub fn run_stage_three_for_clock(
    layout: &RunLayout,
    cell: &CellId,
    cell_idx: usize,
    clock: Clock,
    clock_idx: usize,
    records: &[RqaScalarRecord],
    spec: &StationarityScoreSpec,
    rng_seed: u64,
) -> Result<StageThreeOutcome> {
    let _e = tracing::info_span!("stage_three", cell = %cell, clock = clock.as_str()).entered();

    let mut written = vec![layout.rqa_scalars_path(cell, clock.as_str())];
    let mut raw_scalars: Vec<RawScalar> = Vec::new();

    let mut ks_out: Vec<PerScalarKsSeries> = Vec::with_capacity(RQA_SCALAR_NAMES.len());
    let mut hill_out: Vec<PerScalarHill> = Vec::with_capacity(RQA_SCALAR_NAMES.len());
    let mut hier_out: Vec<PerScalarHierarchical> = Vec::with_capacity(RQA_SCALAR_NAMES.len());

    for (scalar_idx, scalar_name) in RQA_SCALAR_NAMES.iter().enumerate() {
        // (timestamp_ns, value) pairs for this scalar.
        let obs: Vec<(u64, f64)> = records
            .iter()
            .map(|r| (r.first_ts_ns, r.scalar_value(scalar_name)))
            .filter(|(_, v)| v.is_finite())
            .collect();

        // --- KS over sessions of `spec.session_window_ns` (6h in v0.2.0) ---
        let series = ks_session_pair_series_with_window(
            &obs,
            spec.ks_bootstrap_b,
            rng_seed.wrapping_add(scalar_idx as u64),
            spec.session_window_ns,
        );
        let ks_entries: Vec<KsSeriesEntry> = series
            .iter()
            .map(|(sa, sb, r)| KsSeriesEntry {
                session_a: *sa,
                session_b: *sb,
                d: r.d,
                n_a: r.n_a,
                n_b: r.n_b,
                d_ci_lo: r.d_ci_lo,
                d_ci_hi: r.d_ci_hi,
                bootstrap_b: r.bootstrap_b,
            })
            .collect();
        // KS component for the score = mean of |D| across session pairs
        // (a higher mean implies more session-to-session drift = less stationary).
        if !ks_entries.is_empty() {
            let mean_d = ks_entries.iter().filter_map(|e| if e.d.is_finite() { Some(e.d) } else { None })
                .collect::<Vec<_>>();
            if !mean_d.is_empty() {
                let m = mean_d.iter().sum::<f64>() / mean_d.len() as f64;
                raw_scalars.push(RawScalar {
                    cell_idx,
                    clock_idx,
                    scalar_idx,
                    component: ComponentKind::Ks,
                    value: m,
                });
            }
        }
        ks_out.push(PerScalarKsSeries { scalar: scalar_name.to_string(), series: ks_entries });

        // --- Hill estimator ---
        // Hill is defined on positive-valued tails. RQA scalars in [0,1]
        // (RR/DET/LAM/ENTR) need shifting to a positive tail; for L_max and
        // TT we already have positive integers/floats. For the score, we
        // use Hill on the raw positive values (skipping zeros). If the
        // scalar values are too uniform / small / negative, Hill will
        // graceful-fail.
        let positive: Vec<f64> = records
            .iter()
            .map(|r| r.scalar_value(scalar_name))
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        let (estimate, error) = match hill_estimate(&positive) {
            Ok(e) => {
                // Hill component for the score: use |alpha - 2| as a
                // "tail-index distance" proxy (Stage-1 hand-wave: 2 is a
                // common "moderate-tails" reference). The smaller the
                // distance, the more stationary the tail behaviour.
                raw_scalars.push(RawScalar {
                    cell_idx,
                    clock_idx,
                    scalar_idx,
                    component: ComponentKind::Hill,
                    value: (e.alpha - 2.0).abs(),
                });
                (Some(e), None)
            }
            Err(HillError::InsufficientData { n, min_n }) => {
                tracing::debug!(scalar = scalar_name, n, min_n, "hill_insufficient");
                (None, Some(format!("InsufficientData: n={n}, min={min_n}")))
            }
            Err(other) => {
                tracing::warn!(scalar = scalar_name, error = %other, "hill_error");
                (None, Some(format!("{other}")))
            }
        };
        hill_out.push(PerScalarHill { scalar: scalar_name.to_string(), estimate, error });

        // --- Hierarchical: between-session share of variance ---
        let by_session: Vec<(u64, f64)> = records
            .iter()
            .map(|r| (r.first_ts_ns / spec.session_window_ns, r.scalar_value(scalar_name)))
            .filter(|(_, v)| v.is_finite())
            .collect();
        let constant = by_session.windows(2).all(|w| w[0].1 == w[1].1);
        let ratio = session_anova(&by_session);
        let eta_sq = if constant { f64::NAN } else { eta_squared(&ratio) };
        let degenerate = ratio.n_groups <= 1 || !eta_sq.is_finite();
        if !degenerate {
            raw_scalars.push(RawScalar {
                cell_idx,
                clock_idx,
                scalar_idx,
                component: ComponentKind::Hierarchical,
                value: eta_sq,
            });
        }
        hier_out.push(PerScalarHierarchical {
            scalar: scalar_name.to_string(),
            grouping: HIERARCHICAL_GROUPING.to_string(),
            ratio,
            eta_squared: eta_sq,
            degenerate,
        });
    }

    // Persist artifacts.
    let ks_path = layout.ks_series_path(cell, clock.as_str());
    std::fs::write(&ks_path, serde_json::to_string_pretty(&ks_out)?)?;
    written.push(ks_path);

    let hill_path = layout.hill_path(cell, clock.as_str());
    std::fs::write(&hill_path, serde_json::to_string_pretty(&hill_out)?)?;
    written.push(hill_path);

    let hier_path = layout.hierarchical_path(cell, clock.as_str());
    std::fs::write(&hier_path, serde_json::to_string_pretty(&hier_out)?)?;
    written.push(hier_path);

    Ok(StageThreeOutcome {
        cell: cell.clone(),
        clock: clock.as_str().into(),
        n_buckets_in: records.len(),
        n_processed: records.len(),
        n_skipped: 0,
        written,
        raw_scalars,
    })
}

/// Stationarity spec version written by this crate.
pub const STATIONARITY_SPEC_VERSION_V0_2_1: &str = "v0.2.1";

/// v0.2.1 = v0.2.0 with the hierarchical component grouped by session
/// within the cell.
pub fn stationarity_spec_v0_2_1() -> StationarityScoreSpec {
    StationarityScoreSpec {
        version: STATIONARITY_SPEC_VERSION_V0_2_1.into(),
        description: "Stage-1 stationarity score. Components: 0.4·KS + 0.3·hierarchical + \
                      0.3·Hill, rank-normalised within (clock, scalar). Trading sessions are \
                      6-hour fixed windows anchored to the UTC epoch. Hierarchical = share of \
                      each RQA scalar's variance between sessions within the cell (one-way \
                      ANOVA eta squared). Hill estimator k = floor(0.1·n), min N = 200."
            .into(),
        ..StationarityScoreSpec::v0_2_0()
    }
}

/// Persist the StationarityScoreSpec into the run dir after validating it.
pub fn write_and_verify_stationarity_spec(layout: &RunLayout) -> Result<StationarityScoreSpec> {
    let spec = stationarity_spec_v0_2_1();
    spec.validate()
        .map_err(|e| anyhow::anyhow!("StationarityScoreSpec {} failed validation: {e}", spec.version))?;
    let path = layout.stationarity_spec_path();
    if let Some(parent) = path.parent() { std::fs::create_dir_all(parent)?; }
    std::fs::write(&path, spec.to_json_pretty()?)?;
    Ok(spec)
}

/// Combine a population of [`RawScalar`] observations into per-cell
/// Stationarity Scores and persist as JSON.
pub fn write_stationarity_scores(
    layout: &RunLayout,
    raws: &[RawScalar],
    spec: &StationarityScoreSpec,
) -> Result<Vec<StationarityScore>> {
    let scores = compute_stationarity_score(raws, spec);
    let path = layout.stationarity_scores_path();
    std::fs::write(&path, serde_json::to_string_pretty(&scores)?)?;
    Ok(scores)
}

/// Convenience: convert an observation `(first_ts_ns, value)` series into
/// the (sessionised) timestamp the KS pipeline expects. Currently a noop
/// — present so the call site reads as documentation.
#[inline]
pub fn ts_for_session(first_ts_ns: u64) -> u64 {
    first_ts_ns
}

/// Parse one `rqa_scalars.jsonl` line. Numbers go through `str::parse`,
/// which rounds correctly, so stored values reload bit for bit; `null`
/// reloads as `NaN`.
pub fn parse_rqa_scalar_line(line: &str) -> Result<RqaScalarRecord> {
    let body = line.trim().trim_start_matches('{').trim_end_matches('}');
    let mut fields: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
    for kv in body.split(',') {
        let (k, v) = kv.split_once(':').with_context(|| format!("malformed field '{kv}'"))?;
        fields.insert(k.trim().trim_matches('"'), v.trim());
    }
    let get = |k: &str| fields.get(k).copied().with_context(|| format!("missing field '{k}'"));
    let float = |k: &str| -> Result<f64> {
        let v = get(k)?;
        if v == "null" {
            return Ok(f64::NAN);
        }
        v.parse::<f64>().with_context(|| format!("{k}={v}"))
    };
    let int = |k: &str| -> Result<u64> {
        let v = get(k)?;
        v.parse::<u64>().with_context(|| format!("{k}={v}"))
    };
    Ok(RqaScalarRecord {
        idx: int("idx")? as usize,
        window: int("window")?,
        idx_in_window: int("idx_in_window")? as usize,
        first_ts_ns: int("first_ts_ns")?,
        last_ts_ns: int("last_ts_ns")?,
        rr: float("rr")?,
        det: float("det")?,
        lam: float("lam")?,
        l_max: int("l_max")? as usize,
        tt: float("tt")?,
        entr: float("entr")?,
    })
}

/// Read a per-(cell, clock) `rqa_scalars.jsonl` written by
/// [`compute_and_write_rqa_scalars`].
pub fn read_rqa_scalars(path: &std::path::Path) -> Result<Vec<RqaScalarRecord>> {
    use std::io::BufRead;
    let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in std::io::BufReader::new(f).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        out.push(parse_rqa_scalar_line(&line).with_context(|| format!("{}:{}", path.display(), i + 1))?);
    }
    Ok(out)
}

/// Recompute the Stage-3 statistics of every cell from the stored
/// per-bucket RQA scalars of `src`, writing the artifacts and
/// `stage_one/stationarity_raws/<cell>.json` under `dst`. No bucketing,
/// recurrence plots or training are redone.
pub fn rescore_stage_three(src: &RunLayout, dst: &RunLayout, seed: u64) -> Result<Vec<PathBuf>> {
    let spec = write_and_verify_stationarity_spec(dst)?;
    let mut written = vec![dst.stationarity_spec_path()];

    let rec_dir = src.stage_one_dir().join("recurrence");
    let mut cell_dirs: Vec<String> = std::fs::read_dir(&rec_dir)
        .with_context(|| format!("read_dir {}", rec_dir.display()))?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().to_str().map(str::to_string))
        .collect();
    cell_dirs.sort();
    anyhow::ensure!(!cell_dirs.is_empty(), "no cells under {}", rec_dir.display());

    let raws_dir = dst.stage_one_dir().join("stationarity_raws");
    std::fs::create_dir_all(&raws_dir)?;

    for dir_name in &cell_dirs {
        let cell: crate::cell::Cell = dir_name.replacen('_', ":", 1).parse()?;
        let cell_id = cell.id();
        let mut all_raws: Vec<RawScalar> = Vec::new();
        for (clock_idx, clock) in [Clock::Physical, Clock::Event, Clock::InfoTime].into_iter().enumerate() {
            let records = read_rqa_scalars(&src.rqa_scalars_path(&cell_id, clock.as_str()))?;
            std::fs::create_dir_all(dst.stage_three_dir(&cell_id, clock.as_str()))?;
            let outcome = run_stage_three_for_clock(
                dst, &cell_id, 0, clock, clock_idx, &records, &spec, seed,
            )?;
            written.extend(outcome.written.into_iter().skip(1));
            tracing::info!(
                cell = %cell_id,
                clock = clock.as_str(),
                records = records.len(),
                raw_components = outcome.raw_scalars.len(),
                "rescore_clock_complete"
            );
            all_raws.extend(outcome.raw_scalars);
        }
        let raws_path = raws_dir.join(format!("{dir_name}.json"));
        std::fs::write(&raws_path, serde_json::to_string_pretty(&all_raws)?)?;
        written.push(raws_path);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    const H6: u64 = 6 * 3600 * 1_000_000_000;

    fn rec(idx: usize, ts: u64, det: f64) -> RqaScalarRecord {
        RqaScalarRecord {
            idx,
            window: 0,
            idx_in_window: idx,
            first_ts_ns: ts,
            last_ts_ns: ts,
            rr: 0.04 + 0.01 * det,
            det,
            lam: 0.9 * det,
            l_max: 2 + (det * 20.0) as usize,
            tt: 1.5 + det,
            entr: 0.5 + det,
        }
    }

    fn records(shift: f64) -> Vec<RqaScalarRecord> {
        let mut out = Vec::new();
        for s in 0..4_u64 {
            for k in 0..50_usize {
                let noise = ((k * 37 % 50) as f64) / 50.0 - 0.5;
                let level = if s % 2 == 0 { 0.0 } else { shift };
                out.push(rec(out.len(), s * H6 + k as u64 * 1_000_000_000, 0.5 + 0.1 * noise + level));
            }
        }
        out
    }

    fn hier_raw(recs: &[RqaScalarRecord]) -> Vec<RawScalar> {
        let tmp = tempfile::tempdir().unwrap();
        let layout = RunLayout::new(tmp.path(), crate::seed::ExperimentSeed(1));
        let cell = CellId("x:BTC-USDT".into());
        std::fs::create_dir_all(layout.stage_three_dir(&cell, "physical")).unwrap();
        let out = run_stage_three_for_clock(
            &layout, &cell, 0, Clock::Physical, 0, recs, &stationarity_spec_v0_2_1(), 0,
        )
        .unwrap();
        out.raw_scalars
            .into_iter()
            .filter(|r| r.component == ComponentKind::Hierarchical)
            .collect()
    }

    #[test]
    fn rqa_line_roundtrips_bitwise_and_null_is_nan() {
        let r = rec(3, 1_796_686_320_123_456_789, 0.1 + 0.2);
        let back = parse_rqa_scalar_line(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(serde_json::to_string(&back).unwrap(), serde_json::to_string(&r).unwrap());
        assert_eq!(back.det.to_bits(), r.det.to_bits());
        assert_eq!(back.first_ts_ns, r.first_ts_ns);
        let line = serde_json::to_string(&r).unwrap().replace(&format!("\"entr\":{}", r.entr), "\"entr\":null");
        assert!(line.contains("null"));
        assert!(parse_rqa_scalar_line(&line).unwrap().entr.is_nan());
    }

    #[test]
    fn eta_squared_matches_definition() {
        let r = session_anova(&[(0_u64, 1.0), (0, 3.0), (1, 5.0), (1, 7.0)]);
        assert!((eta_squared(&r) - 16.0 / 20.0).abs() < 1e-12);
        let one = session_anova(&[(0_u64, 1.0), (0, 2.0)]);
        assert_eq!(eta_squared(&one), 0.0);
        let flat = session_anova(&[(0_u64, 1.0), (1, 1.0)]);
        assert!(eta_squared(&flat).is_nan());
    }

    #[test]
    fn hierarchical_emitted_per_scalar_and_grows_with_session_shift() {
        let stable = hier_raw(&records(0.0));
        let shifted = hier_raw(&records(0.2));
        assert_eq!(stable.len(), 6);
        assert!(stable.iter().all(|r| r.value < 0.05));
        let det = |v: &[RawScalar]| v.iter().find(|r| r.scalar_idx == 1).unwrap().value;
        assert!(det(&shifted) > 0.8);
    }

    #[test]
    fn hierarchical_skips_constant_scalar() {
        let mut recs = records(0.2);
        for r in recs.iter_mut() {
            r.rr = 0.05;
        }
        let raws = hier_raw(&recs);
        assert!(raws.iter().all(|r| r.scalar_idx != 0));
        assert_eq!(raws.len(), 5);
    }

    #[test]
    fn rescore_reproduces_ks_and_hill_and_adds_hierarchical() {
        let tmp = tempfile::tempdir().unwrap();
        let src = RunLayout::new(tmp.path().join("src"), crate::seed::ExperimentSeed(7));
        let dst = RunLayout::new(tmp.path().join("dst"), crate::seed::ExperimentSeed(7));
        let cell = CellId("venue:BTC-USDT".into());
        let recs = records(0.1);
        let spec = stationarity_spec_v0_2_1();
        let mut direct: Vec<RawScalar> = Vec::new();
        for (i, clock) in [Clock::Physical, Clock::Event, Clock::InfoTime].into_iter().enumerate() {
            let dir = src.stage_three_dir(&cell, clock.as_str());
            std::fs::create_dir_all(&dir).unwrap();
            let body: String = recs.iter().map(|r| serde_json::to_string(r).unwrap() + "\n").collect();
            std::fs::write(src.rqa_scalars_path(&cell, clock.as_str()), body).unwrap();
            direct.extend(
                run_stage_three_for_clock(&src, &cell, 0, clock, i, &recs, &spec, 0).unwrap().raw_scalars,
            );
        }
        rescore_stage_three(&src, &dst, 0).unwrap();
        let raws_path = dst.stage_one_dir().join("stationarity_raws").join("venue_BTC-USDT.json");
        let got: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(raws_path).unwrap()).unwrap();
        assert_eq!(got, serde_json::to_value(&direct).unwrap());
        assert!(direct.iter().any(|r| r.component == ComponentKind::Hierarchical));
        assert!(direct.iter().any(|r| r.component == ComponentKind::Ks));
        let spec_json = std::fs::read_to_string(dst.stationarity_spec_path()).unwrap();
        assert!(spec_json.contains("v0.2.1"));
    }
}
