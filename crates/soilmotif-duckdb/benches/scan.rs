use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use soilmotif_duckdb::zarr_scan::{Params, Row, Source};
use std::hint::black_box;

fn scan(c: &mut Criterion) {
    let Some(store) = std::env::var_os("SOILMOTIF_BENCH_STORE") else {
        eprintln!("Skipping scan benchmarks: set SOILMOTIF_BENCH_STORE to a local Zarr store");
        return;
    };
    let source = Source::open(store.to_str().expect("store path must be valid Unicode"))
        .expect("open benchmark store");
    let params = Params {
        depth: false,
        property: "soc".into(),
        a: 5.0,
        b: 30.0,
        y_min: f64::NEG_INFINITY,
        y_max: f64::INFINITY,
        x_min: f64::NEG_INFINITY,
        x_max: f64::INFINITY,
    };
    let tiles = source.plan(&params).expect("plan full-store scan");
    let pixels: u64 = tiles
        .iter()
        .map(|tile| ((tile.y.end - tile.y.start) * (tile.x.end - tile.x.start)) as u64)
        .sum();
    let decoded: Vec<_> = tiles
        .iter()
        .map(|tile| {
            source
                .decode_tile(&params, tile)
                .expect("decode benchmark tile")
        })
        .collect();
    let mut rows = Vec::<Row>::new();

    let mut group = c.benchmark_group("scan");
    group.throughput(Throughput::Elements(pixels));
    group.bench_function(BenchmarkId::new("decode_only", "full_bbox"), |b| {
        b.iter(|| {
            for tile in &tiles {
                black_box(
                    source
                        .decode_tile(&params, tile)
                        .expect("decode benchmark tile"),
                );
            }
        });
    });
    group.bench_function(BenchmarkId::new("math_only", "full_bbox"), |b| {
        b.iter(|| {
            for (tile, data) in tiles.iter().zip(&decoded) {
                source
                    .compute_tile(&params, tile, data, &mut rows)
                    .expect("compute benchmark tile");
                black_box(&rows);
            }
        });
    });
    group.bench_function(BenchmarkId::new("full_scan", "full_bbox"), |b| {
        b.iter(|| {
            for tile in &tiles {
                source
                    .read_tile(&params, tile, &mut rows)
                    .expect("read benchmark tile");
                black_box(&rows);
            }
        });
    });
    group.finish();
}

criterion_group!(benches, scan);
criterion_main!(benches);
