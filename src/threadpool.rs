//! Lightweight persistent thread pool for parallelizing CPU compute kernels.
//!
//! Avoids OS thread creation overhead on every transformer layer while keeping
//! a simple synchronous `parallel_for` API with zero external crate dependencies.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type TaskFn = fn(*const (), usize, usize);

struct Job {
    generation: u64,
    func: TaskFn,
    ctx: *const (),
    total: usize,
    active_workers: usize,
    shutdown: bool,
}

// SAFETY: `ctx` is only dereferenced while the submitting thread blocks on
// `done_cvar` waiting for all workers to finish the generation.
unsafe impl Send for Job {}

struct Shared {
    state: Mutex<Job>,
    work_cvar: Condvar,
    done_cvar: Condvar,
    completed: AtomicUsize,
}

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
            state: Mutex::new(Job {
                generation: 0,
                func: noop_task,
                ctx: std::ptr::null(),
                total: 0,
                active_workers: 0,
                shutdown: false,
            }),
            work_cvar: Condvar::new(),
            done_cvar: Condvar::new(),
            completed: AtomicUsize::new(0),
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

    /// Execute `f(start, end)` across disjoint sub-ranges covering `0..total`.
    pub fn parallel_for<F>(&self, total: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        if self.num_threads <= 1 || total <= 1 {
            f(0, total);
            return;
        }

        let active = self.num_threads.min(total);
        let ctx_ptr = (&f as *const F) as *const ();

        fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
            // SAFETY: `ctx` points to `f` on the caller's stack, which remains
            // alive until all workers signal completion below.
            let func = unsafe { &*(ctx as *const F) };
            func(start, end);
        }

        self.shared.completed.store(0, Ordering::Release);
        {
            let mut job = self.shared.state.lock().expect("threadpool mutex poisoned");
            job.func = trampoline::<F>;
            job.ctx = ctx_ptr;
            job.total = total;
            job.active_workers = active;
            job.generation += 1;
        }
        self.shared.work_cvar.notify_all();

        // Calling thread executes chunk 0.
        let (s0, e0) = partition(total, active, 0);
        if s0 < e0 {
            f(s0, e0);
        }

        // Wait for the (active - 1) background workers to finish.
        let expected = active - 1;
        if self.shared.completed.load(Ordering::Acquire) < expected {
            let mut job = self.shared.state.lock().expect("threadpool mutex poisoned");
            while self.shared.completed.load(Ordering::Acquire) < expected {
                job = self
                    .shared
                    .done_cvar
                    .wait(job)
                    .expect("threadpool condvar poisoned");
            }
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        {
            let mut job = self.shared.state.lock().expect("threadpool mutex poisoned");
            job.shutdown = true;
            job.generation += 1;
        }
        self.shared.work_cvar.notify_all();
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
        let (func, ctx, total, active) = {
            let mut job = shared.state.lock().expect("threadpool mutex poisoned");
            while job.generation == last_gen {
                job = shared
                    .work_cvar
                    .wait(job)
                    .expect("threadpool condvar poisoned");
            }
            if job.shutdown {
                return;
            }
            last_gen = job.generation;
            (job.func, job.ctx, job.total, job.active_workers)
        };

        if worker_id < active {
            let (s, e) = partition(total, active, worker_id);
            if s < e {
                func(ctx, s, e);
            }
            let prev = shared.completed.fetch_add(1, Ordering::AcqRel);
            if prev + 1 == active - 1 {
                let _guard = shared.state.lock().expect("threadpool mutex poisoned");
                shared.done_cvar.notify_one();
            }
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
        let sum = AtomicUsize::new(0);
        pool.parallel_for(1000, |s, e| {
            let local: usize = (s..e).sum();
            sum.fetch_add(local, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), (0..1000usize).sum());
    }
}
