//! Standalone allocator diagnostic. Build with rustc -O and run on the benchmark host.

use std::alloc::{alloc_zeroed, Layout};
use std::hint::black_box;
use std::time::Instant;

fn reserved_then_initialized(len: usize) -> Vec<f32> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .expect("diagnostic allocation");
    values.resize(len, 0.0);
    values
}

fn zeroed_allocation(len: usize) -> Vec<f32> {
    if len == 0 {
        return Vec::new();
    }
    let layout = Layout::array::<f32>(len).expect("diagnostic layout");
    // SAFETY: layout is nonzero and valid for len f32 values. The global
    // allocator returns aligned, zero-initialized memory or null.
    let pointer = unsafe { alloc_zeroed(layout) }.cast::<f32>();
    assert!(!pointer.is_null(), "diagnostic allocation");
    // SAFETY: the allocation has exactly this capacity/layout, all-zero f32 is
    // valid, and Vec takes exclusive ownership using the same global allocator.
    unsafe { Vec::from_raw_parts(pointer, len, len) }
}

fn sample(operation: fn(usize) -> Vec<f32>, len: usize, read: bool) -> u128 {
    let start = Instant::now();
    let values = operation(black_box(len));
    if read {
        black_box(values.iter().copied().sum::<f32>());
    } else {
        black_box(&values);
    }
    drop(values);
    start.elapsed().as_nanos()
}

fn main() {
    const WARMUPS: usize = 25;
    const REPEATS: usize = 200;
    const ROUNDS: usize = 5;
    let strategies: [(&str, fn(usize) -> Vec<f32>); 3] = [
        ("vec_zero", |len| vec![0.0; len]),
        ("reserve_resize", reserved_then_initialized),
        ("fallible_zeroed", zeroed_allocation),
    ];
    println!("len,read_all,strategy,round,min_ns,median_ns,p95_ns,warmups,repeats");
    for len in [64, 4096, 65536] {
        for read in [false, true] {
            for round in 0..ROUNDS {
                for index in 0..strategies.len() {
                    let (name, operation) = strategies[(index + round) % strategies.len()];
                    for _ in 0..WARMUPS {
                        sample(operation, len, read);
                    }
                    let mut samples: Vec<_> =
                        (0..REPEATS).map(|_| sample(operation, len, read)).collect();
                    samples.sort_unstable();
                    let median = (samples[REPEATS / 2 - 1] + samples[REPEATS / 2]) as f64 / 2.0;
                    println!(
                        "{len},{read},{name},{round},{},{median},{},{WARMUPS},{REPEATS}",
                        samples[0],
                        samples[REPEATS * 95 / 100 - 1]
                    );
                }
            }
        }
    }
}
