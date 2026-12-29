//! A team of threads that share the work of one operation. Every element is calculated as it
//! would be by a single thread, so results do not depend on the number of threads.

use crate::TensorError;
use crate::backend::reserve;
use std::any::Any;
use std::cell::Cell;
use std::collections::VecDeque;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, Thread};

/// The chosen number of threads; 0 before the first use.
static THREADS: AtomicUsize = AtomicUsize::new(0);

/// How many threads an operation may use, including the one that calls it.
pub fn get_num_threads() -> usize {
    match THREADS.load(Ordering::Relaxed) {
        0 => {
            // The variable that PyTorch reads too, often set for programs with many processes.
            let chosen = std::env::var("OMP_NUM_THREADS").ok();
            let chosen = chosen.and_then(|threads| threads.trim().parse().ok());
            let threads = chosen
                .filter(|&threads| threads > 0)
                .unwrap_or_else(fast_cores);
            // Keep a number that another thread has set in the meantime.
            let set = THREADS.compare_exchange(0, threads, Ordering::Relaxed, Ordering::Relaxed);
            set.map_or_else(|chosen| chosen, |_| threads)
        }
        threads => threads,
    }
}

/// Choose how many threads an operation may use. This never changes a result.
pub fn set_num_threads(threads: usize) -> Result<(), TensorError> {
    if threads == 0 {
        return Err(TensorError(
            "set_num_threads expects a positive integer".into(),
        ));
    }
    THREADS.store(threads, Ordering::Relaxed);
    Ok(())
}

/// The cores to use by default: on Apple's chips only the fast ones, as PyTorch does.
fn fast_cores() -> usize {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::{c_char, c_int, c_void};
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const c_char,
                old: *mut c_void,
                old_len: *mut usize,
                new: *mut c_void,
                new_len: usize,
            ) -> c_int;
        }
        let (mut cores, mut len) = (0 as c_int, size_of::<c_int>());
        // SAFETY: the name ends with a zero byte, `cores` has room for the `len` bytes of this
        // int, and a null pointer means that nothing is changed.
        let status = unsafe {
            sysctlbyname(
                c"hw.perflevel0.physicalcpu".as_ptr(),
                (&raw mut cores).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if status == 0 && cores > 0 {
            return cores as usize;
        }
    }
    thread::available_parallelism().map_or(1, usize::from)
}

/// One operation that is cut into parts.
struct Job {
    /// Only called for a part that was taken from `next`, see `run`.
    task: &'static (dyn Fn(usize) + Sync),
    parts: usize,
    next: AtomicUsize,
    finished: AtomicUsize,
    /// How many more threads may help.
    seats: AtomicUsize,
    caller: Thread,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

impl Job {
    /// Work on parts until none is left.
    fn work(&self) {
        let outer = INSIDE.replace(true);
        loop {
            let part = self.next.fetch_add(1, Ordering::Relaxed);
            if part >= self.parts {
                break;
            }
            if let Err(panic) = catch_unwind(AssertUnwindSafe(|| (self.task)(part))) {
                lock(&self.panic).get_or_insert(panic);
            }
            // Release: the caller sees everything this part wrote.
            if self.finished.fetch_add(1, Ordering::Release) + 1 == self.parts {
                self.caller.unpark();
            }
        }
        INSIDE.set(outer);
    }
}

thread_local! {
    /// Whether this thread is working on a part. Operations inside it do not split again.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

struct Team {
    jobs: Mutex<VecDeque<Arc<Job>>>,
    /// Counts all jobs ever added, so that threads notice a new one without the lock.
    added: AtomicUsize,
    wake: Condvar,
    helpers: Mutex<usize>,
    /// The process that the helpers belong to; 0 before the first one.
    process: AtomicU32,
}

static TEAM: Team = Team {
    jobs: Mutex::new(VecDeque::new()),
    added: AtomicUsize::new(0),
    wake: Condvar::new(),
    helpers: Mutex::new(0),
    process: AtomicU32::new(0),
};

/// How often to look for work or for the end of a job before sleeping. Waking a thread takes
/// longer than many operations.
const SPINS: usize = 5_000;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // Nothing is left half changed when a thread panics.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// More threads than any computer has fast cores for one operation, to protect the system from a
/// wrong number.
const MOST_THREADS: usize = 256;

/// The next job with work left. Looks for it for a while before sleeping, because the next operation
/// often follows at once, also if the others were faster to finish the last one.
fn next_job() -> Arc<Job> {
    let mut spins = 0;
    let mut jobs = lock(&TEAM.jobs);
    loop {
        let seen = TEAM.added.load(Ordering::Relaxed);
        // Seats change only while the list is locked.
        let open = jobs.iter().find(|job| {
            job.next.load(Ordering::Relaxed) < job.parts && job.seats.load(Ordering::Relaxed) > 0
        });
        if let Some(job) = open {
            job.seats.fetch_sub(1, Ordering::Relaxed);
            return Arc::clone(job);
        }
        if spins < SPINS {
            drop(jobs);
            while spins < SPINS && TEAM.added.load(Ordering::Relaxed) == seen {
                spins += 1;
                std::hint::spin_loop();
            }
            jobs = lock(&TEAM.jobs);
        } else {
            jobs = TEAM.wake.wait(jobs).unwrap_or_else(PoisonError::into_inner);
            spins = 0;
        }
    }
}

/// The endless loop of a helper.
fn help() {
    loop {
        next_job().work();
    }
}

/// Call `task` once with every number below `parts`, on several threads if there are any.
fn run(parts: usize, task: &(dyn Fn(usize) + Sync)) {
    let threads = get_num_threads().min(parts).min(MOST_THREADS);
    if threads <= 1 || INSIDE.get() {
        return (0..parts).for_each(task);
    }
    // A process made by `fork` has a copy of the team without its threads, whose locks may be
    // held forever. It works alone.
    let (process, relaxed) = (std::process::id(), Ordering::Relaxed);
    let owner = TEAM.process.compare_exchange(0, process, relaxed, relaxed);
    if owner.is_err_and(|owner| owner != process) {
        return (0..parts).for_each(task);
    }
    {
        let mut helpers = lock(&TEAM.helpers);
        while *helpers < threads - 1 {
            let builder = thread::Builder::new().name("rustorch".into());
            if builder.spawn(help).is_err() {
                break; // The caller can do everything alone.
            }
            *helpers += 1;
        }
    }
    // SAFETY: this only extends a lifetime. `task` is called only for a part below `parts`, and
    // this function does not return or unwind before all of those calls have finished. A helper
    // that comes later may still hold the job, but finds no part and does not call `task`.
    let task = unsafe {
        std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(task)
    };
    let job = Arc::new(Job {
        task,
        parts,
        next: AtomicUsize::new(0),
        finished: AtomicUsize::new(0),
        seats: AtomicUsize::new(threads - 1),
        caller: thread::current(),
        panic: Mutex::new(None),
    });
    lock(&TEAM.jobs).push_back(Arc::clone(&job));
    TEAM.added.fetch_add(1, Ordering::Relaxed);
    for _ in 1..threads {
        TEAM.wake.notify_one();
    }
    // The caller takes parts too, so nothing waits for helpers that are busy.
    job.work();
    lock(&TEAM.jobs).retain(|other| !Arc::ptr_eq(other, &job));
    let mut spins = 0;
    while job.finished.load(Ordering::Acquire) < parts {
        spins += 1;
        if spins < SPINS {
            std::hint::spin_loop();
        } else {
            thread::park();
        }
    }
    if let Some(panic) = lock(&job.panic).take() {
        resume_unwind(panic);
    }
}

/// The number of parts for `len` elements, if fewer than `grain` are not worth a thread.
pub fn parts_of(len: usize, grain: usize) -> usize {
    let (useful, threads) = (len / grain.max(1), get_num_threads());
    // Two for each thread, so that a slow core does not hold up the others.
    if useful < 2 || threads == 1 {
        1
    } else {
        useful.min(threads.saturating_mul(2))
    }
}

/// A part of a new vector, which its thread fills from the start to the end. Unlike zeroed
/// memory, it is written only once.
pub struct Slots<'a, T>(&'a mut [MaybeUninit<T>]);

impl<'a, T: Copy> Slots<'a, T> {
    /// How many elements are still missing.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Append all `values` and return them.
    pub fn extend(&mut self, values: impl ExactSizeIterator<Item = T>) -> &'a mut [T] {
        let (slots, rest) = std::mem::take(&mut self.0).split_at_mut(values.len());
        self.0 = rest;
        let mut written = 0;
        for (slot, value) in slots.iter_mut().zip(values) {
            slot.write(value);
            written += 1;
        }
        // The length of an iterator is only a promise.
        assert_eq!(written, slots.len());
        // SAFETY: the loop has written every one of these slots, and `MaybeUninit<T>` has the
        // layout of `T`.
        unsafe { &mut *(std::ptr::from_mut(slots) as *mut [T]) }
    }
}

/// A vector of the `len` elements that `make` yields for ranges of positions.
pub fn collect<T: Copy + Send, I: ExactSizeIterator<Item = T>>(
    len: usize,
    grain: usize,
    make: impl Fn(Range<usize>) -> I + Sync,
) -> Result<Vec<T>, TensorError> {
    collect_rows((len, 1), no_output(), grain, |first, output, _| {
        output.extend(make(first..first + output.len()));
    })
}

/// Like `for_rows`, but the first output is a new vector of `len` elements.
pub fn collect_rows<T: Copy + Send, B: Send>(
    (len, width): (usize, usize),
    second: (&mut [B], usize),
    grain: usize,
    write: impl Fn(usize, &mut Slots<'_, T>, &mut [B]) + Sync,
) -> Result<Vec<T>, TensorError> {
    let mut output = reserve(len)?;
    if len == 0 {
        return Ok(output);
    }
    assert_ne!(width, 0);
    let slots = &mut output.spare_capacity_mut()[..len];
    for_rows((slots, width), second, grain, |first, slots, second| {
        let mut slots = Slots(slots);
        write(first, &mut slots, second);
        assert_eq!(slots.len(), 0);
    });
    // SAFETY: there is room for `len` elements. `for_rows` has passed on each of them and any
    // panic, and `Slots` only shrinks by elements that it has written.
    unsafe { output.set_len(len) };
    Ok(output)
}

/// The second output of `for_rows` for operations that have only one.
pub fn no_output() -> (&'static mut [()], usize) {
    (&mut [], 0)
}

/// Give rows of two outputs to the threads: `width` elements of `first` and `other_width` of
/// `second` belong to one row; the last row may be shorter. Calls
/// `write(number of the first row, rows, other rows)`.
/// `grain` is the number of elements of `first` that are worth a thread.
pub fn for_rows<A: Send, B: Send>(
    (first, width): (&mut [A], usize),
    (second, other_width): (&mut [B], usize),
    grain: usize,
    write: impl Fn(usize, &mut [A], &mut [B]) + Sync,
) {
    if first.is_empty() || width == 0 {
        return;
    }
    let count = first.len().div_ceil(width);
    let parts = parts_of(first.len(), grain).min(count);
    if parts <= 1 {
        return write(0, first, second);
    }
    // Rather a few more parts than uneven ones: 11 rows in parts of 2 would keep one of 4 threads
    // busy with 4 rows.
    let size = count / parts;
    rows(
        first,
        size * width,
        second,
        size * other_width,
        count.div_ceil(size),
        |part, first, second| write(part * size, first, second),
    );
}

/// `for_rows` with one row at a time and a `write` that can fail. The last row may be shorter.
pub fn for_matrices<A: Send, B: Send>(
    (first, width): (&mut [A], usize),
    (second, other_width): (&mut [B], usize),
    grain: usize,
    write: impl Fn(usize, &mut [A], &mut [B]) -> Result<(), TensorError> + Sync,
) -> Result<(), TensorError> {
    let failed = Mutex::new(None);
    for_rows(
        (first, width),
        (second, other_width),
        grain,
        |start, first, second| {
            for (row, first) in first.chunks_mut(width).enumerate() {
                let second = &mut second[row * other_width..(row + 1) * other_width];
                if let Err(error) = write(start + row, first, second) {
                    *lock(&failed) = Some(error);
                    return;
                }
            }
        },
    );
    let failed = failed.into_inner().unwrap_or_else(PoisonError::into_inner);
    failed.map_or(Ok(()), Err)
}

/// Cut both slices into `parts` pieces of the given sizes, and call `write` for each pair.
fn rows<A: Send, B: Send>(
    mut first: &mut [A],
    size: usize,
    mut second: &mut [B],
    other_size: usize,
    parts: usize,
    write: impl Fn(usize, &mut [A], &mut [B]) + Sync,
) {
    let pieces: Vec<_> = (0..parts)
        .map(|_| {
            // The last piece may be shorter.
            let (first_len, second_len) = (first.len(), second.len());
            let (piece, rest) = std::mem::take(&mut first).split_at_mut(size.min(first_len));
            let (other, other_rest) =
                std::mem::take(&mut second).split_at_mut(other_size.min(second_len));
            (first, second) = (rest, other_rest);
            Mutex::new(Some((piece, other)))
        })
        .collect();
    run(parts, &|part| {
        let piece = lock(&pieces[part]).take();
        if let Some((first, second)) = piece {
            write(part, first, second);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_element_is_written_once_in_order() {
        for len in [0, 1, 7, 64, 1_000, 10_007] {
            for grain in [1, 3, 100, 1_000_000] {
                let expected: Vec<usize> = (0..len).collect();
                assert_eq!(collect(len, grain, |range| range).unwrap(), expected);
                let (mut rows, mut numbers) = (vec![0; len], vec![0; len.div_ceil(5)]);
                for_rows(
                    (&mut rows, 5),
                    (&mut numbers, 1),
                    grain,
                    |first, rows, numbers| {
                        assert_eq!(rows.len().div_ceil(5), numbers.len());
                        (first * 5..).zip(rows).for_each(|(i, row)| *row += i);
                        (first..).zip(numbers).for_each(|(i, number)| *number += i);
                    },
                );
                assert_eq!(rows, expected);
                assert_eq!(numbers, expected[..numbers.len()]);
            }
        }
    }

    #[test]
    fn many_callers_and_operations_inside_operations() {
        thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..200 {
                        let sums = collect(64, 1, |range| {
                            range.map(|i| collect(50, 1, |inner| inner).unwrap().len() + i)
                        });
                        assert_eq!(sums.unwrap(), (50..114).collect::<Vec<_>>());
                    }
                });
            }
        });
    }

    #[cfg(unix)]
    #[test]
    fn a_forked_process_does_not_wait_for_the_team() {
        use std::ffi::{c_int, c_uint};
        unsafe extern "C" {
            fn fork() -> c_int;
            fn alarm(seconds: c_uint) -> c_uint;
            fn _exit(status: c_int) -> !;
            fn waitpid(process: c_int, status: *mut c_int, options: c_int) -> c_int;
        }
        set_num_threads(4).unwrap();
        let sum = || {
            collect(100, 1, |range| range)
                .unwrap()
                .iter()
                .sum::<usize>()
        };
        assert_eq!(sum(), 4950); // Now this process has a team.
        let jobs = lock(&TEAM.jobs);
        // SAFETY: the child only calculates and ends without returning to the test. The alarm
        // ends it if it waits for the lock, of which its copy stays locked.
        let child = unsafe { fork() };
        if child == 0 {
            // SAFETY: both take plain numbers, and the child does not need to clean up.
            unsafe {
                alarm(10);
                _exit((sum() != 4950).into());
            }
        }
        drop(jobs);
        let mut status = -1;
        // SAFETY: `status` is a valid place for the result.
        assert_eq!(unsafe { waitpid(child, &mut status, 0) }, child);
        assert_eq!(status, 0);
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_team_survives() {
        let bad = || collect(100, 1, |range| range.inspect(|&i| assert_ne!(i, 60)));
        assert!(catch_unwind(bad).is_err());
        assert_eq!(collect(100, 1, |range| range).unwrap().len(), 100);
        assert!(set_num_threads(0).is_err());
    }
}
