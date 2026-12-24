//! Low-latency hybrid spin-wait + condvar persistent thread pool for CPU compute kernels.
//!
//! Uses a lock-free atomic generation counter with bounded spinning between back-to-back
//! `parallel_for` calls (sub-microsecond wakeup across 400+ GEMMs per token) and parks
//! workers on a `Condvar` when idle so background CPU usage drops to zero.

use std::cell::UnsafeCell;
use std::hint;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type TaskFn = fn(*const (), usize, usize);

/// Spin iterations before a worker parks itself on the condvar (~200–400 µs on modern CPUs).
const WORKER_SPIN_ITERS: u32 = 40_000;

struct Job {
    func: TaskFn,
    ctx: *const (),
    total: usize,
    active_workers: usize,
    /// When `> 0`, workers dynamically grab chunks of `chunk_size` via `Shared::next_idx`.
    /// When `0`, uses static balanced partitioning across `active_workers`.
    chunk_size: usize,
}

struct Shared {
    job: UnsafeCell<Job>,
    generation: AtomicU64,
    next_idx: AtomicUsize,
    completed: AtomicUsize,
    sleepers: AtomicUsize,
    shutdown: AtomicBool,
    park_lock: Mutex<()>,
    work_cvar: Condvar,
}

// SAFETY: `job` is written only by the submitting thread when no worker is active
// (`completed == expected`), published via `generation.store(..., Release)`, and read by
// workers only after observing the new `generation` with `Ordering::Acquire`.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// Persistent worker thread pool.
pub struct ThreadPool {
    num_threads: usize,
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    /// Create a pool with `num_threads` total threads (including the calling thread).
    /// Passing `0` auto-detects available parallelism.
    pub fn new(num_threads: usize) -> Self {
        let n = if num_threads == 0 {
            thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(4)
        } else {
            num_threads
        }
        .max(1);

        let shared = Arc::new(Shared {
            job: UnsafeCell::new(Job {
                func: noop_task,
                ctx: std::ptr::null(),
                total: 0,
                active_workers: 0,
                chunk_size: 0,
            }),
            generation: AtomicU64::new(0),
            next_idx: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            park_lock: Mutex::new(()),
            work_cvar: Condvar::new(),
        });

        let mut handles = Vec::with_capacity(n.saturating_sub(1));
        for worker_id in 1..n {
            let shared_clone = Arc::clone(&shared);
            handles.push(thread::spawn(move || worker_loop(worker_id, shared_clone)));
        }

        Self {
            num_threads: n,
            shared,
            handles,
        }
    }

    /// Number of threads participating in `parallel_for`.
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Execute `f(start, end)` across disjoint sub-ranges covering `0..total` using static partitioning.
    pub fn parallel_for<F>(&self, total: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.dispatch(total, 0, f);
    }

    /// Execute `f(start, end)` across disjoint chunks of up to `chunk_size` covering `0..total`
    /// using lock-free dynamic work-stealing (`AtomicUsize::fetch_add`).
    ///
    /// Eliminates tail-latency stragglers caused by cloud hypervisor vCPU preemption or
    /// heterogeneous P-core / E-core CPUs.
    pub fn parallel_for_chunks<F>(&self, total: usize, chunk_size: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.dispatch(total, chunk_size.max(1), f);
    }

    fn dispatch<F>(&self, total: usize, chunk_size: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        if self.num_threads <= 1 || total <= 1 || (chunk_size > 0 && total <= chunk_size) {
            f(0, total);
            return;
        }

        let max_chunks = if chunk_size > 0 {
            total.div_ceil(chunk_size)
        } else {
            total
        };
        let active = self.num_threads.min(max_chunks);
        if active <= 1 {
            f(0, total);
            return;
        }
        let ctx_ptr = (&f as *const F) as *const ();

        fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
            // SAFETY: `ctx` points to `f` on the caller's stack, which remains
            // alive until all workers signal completion below.
            let func = unsafe { &*(ctx as *const F) };
            func(start, end);
        }

        // Publish job payload before bumping `generation` with Release ordering.
        // SAFETY: No workers are executing from any previous generation.
        unsafe {
            *self.shared.job.get() = Job {
                func: trampoline::<F>,
                ctx: ctx_ptr,
                total,
                active_workers: active,
                chunk_size,
            };
        }
        self.shared.next_idx.store(0, Ordering::Release);
        self.shared.completed.store(0, Ordering::Release);
        let next_gen = self.shared.generation.load(Ordering::Relaxed) + 1;
        self.shared.generation.store(next_gen, Ordering::Release);

        // Only acquire the mutex / syscall if one or more workers are parked on the condvar.
        if self.shared.sleepers.load(Ordering::Acquire) > 0 {
            let _guard = self
                .shared
                .park_lock
                .lock()
                .expect("threadpool mutex poisoned");
            self.shared.work_cvar.notify_all();
        }

        // Calling thread executes chunk(s).
        if chunk_size > 0 {
            loop {
                let s = self.shared.next_idx.fetch_add(chunk_size, Ordering::Relaxed);
                if s >= total {
                    break;
                }
                let e = (s + chunk_size).min(total);
                f(s, e);
            }
        } else {
            let (s0, e0) = partition(total, active, 0);
            if s0 < e0 {
                f(s0, e0);
            }
        }

        // Wait for the (active - 1) background workers to complete.
        let expected = active - 1;
        let mut spins = 0u32;
        while self.shared.completed.load(Ordering::Acquire) < expected {
            if spins < 2048 {
                hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        let next_gen = self.shared.generation.load(Ordering::Relaxed) + 1;
        self.shared.generation.store(next_gen, Ordering::Release);
        {
            let _guard = self
                .shared
                .park_lock
                .lock()
                .expect("threadpool mutex poisoned");
            self.shared.work_cvar.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn noop_task(_: *const (), _: usize, _: usize) {}

#[inline]
fn partition(total: usize, workers: usize, id: usize) -> (usize, usize) {
    let base = total / workers;
    let rem = total % workers;
    let start = id * base + id.min(rem);
    let end = start + base + usize::from(id < rem);
    (start, end)
}

fn worker_loop(worker_id: usize, shared: Arc<Shared>) {
    let mut last_gen = 0u64;
    loop {
        // Fast path: spin briefly waiting for the next generation.
        let mut cur_gen = shared.generation.load(Ordering::Acquire);
        if cur_gen == last_gen {
            for _ in 0..WORKER_SPIN_ITERS {
                hint::spin_loop();
                cur_gen = shared.generation.load(Ordering::Acquire);
                if cur_gen != last_gen {
                    break;
                }
            }
        }

        // Slow path: park on condvar when idle so background CPU drops to 0%.
        if cur_gen == last_gen {
            let mut guard = shared.park_lock.lock().expect("threadpool mutex poisoned");
            shared.sleepers.fetch_add(1, Ordering::SeqCst);
            loop {
                cur_gen = shared.generation.load(Ordering::Acquire);
                if cur_gen != last_gen {
                    break;
                }
                guard = shared
                    .work_cvar
                    .wait(guard)
                    .expect("threadpool condvar poisoned");
            }
            shared.sleepers.fetch_sub(1, Ordering::Release);
        }

        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        last_gen = cur_gen;

        // SAFETY: `generation.load(Acquire)` synchronizes with the publisher's `Release`.
        let (func, ctx, total, active, chunk_size) = unsafe {
            let j = &*shared.job.get();
            (j.func, j.ctx, j.total, j.active_workers, j.chunk_size)
        };

        if worker_id < active {
            if chunk_size > 0 {
                loop {
                    let s = shared.next_idx.fetch_add(chunk_size, Ordering::Relaxed);
                    if s >= total {
                        break;
                    }
                    let e = (s + chunk_size).min(total);
                    func(ctx, s, e);
                }
            } else {
                let (s, e) = partition(total, active, worker_id);
                if s < e {
                    func(ctx, s, e);
                }
            }
            shared.completed.fetch_add(1, Ordering::AcqRel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn parallel_for_covers_every_index_once() {
        let pool = ThreadPool::new(4);
        for _ in 0..32 {
            let sum = AtomicUsize::new(0);
            pool.parallel_for(1000, |s, e| {
                let local: usize = (s..e).sum();
                sum.fetch_add(local, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), (0..1000usize).sum());
        }
    }

    #[test]
    fn parallel_for_chunks_covers_every_index_once() {
        let pool = ThreadPool::new(4);
        for &chunk in &[1usize, 4, 16, 64, 512, 2000] {
            let sum = AtomicUsize::new(0);
            pool.parallel_for_chunks(1003, chunk, |s, e| {
                let local: usize = (s..e).sum();
                sum.fetch_add(local, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), (0..1003usize).sum());
        }
    }
}
