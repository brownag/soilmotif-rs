use std::collections::VecDeque;
use std::ffi::OsStr;
use std::num::NonZeroUsize;
use std::sync::{Mutex, OnceLock};

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

const BUDGET_VAR: &str = "SOILMOTIF_DECODE_WORKERS";
static BUDGET: OnceLock<Result<Option<NonZeroUsize>, String>> = OnceLock::new();
static POOL: OnceLock<Result<DecodePool, String>> = OnceLock::new();

#[derive(Clone, Copy)]
pub(super) enum Policy {
    Serial,
    Shared,
    Borrow,
}

fn budget(value: Option<&OsStr>) -> Result<Option<NonZeroUsize>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    value
        .to_str()
        .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse::<usize>().ok())
        .map(NonZeroUsize::new)
        .ok_or_else(|| format!("{BUDGET_VAR} must be a nonnegative integer"))
}

pub(super) fn admit(
    policy: Policy,
    has_tiles: bool,
    #[cfg(feature = "decode-test-hooks")] trace: Option<&super::decode_test_hooks::Trace>,
) -> Result<Option<Admission<'static>>, super::BoxErr> {
    if matches!(policy, Policy::Serial) {
        return Ok(None);
    }
    let count = BUDGET
        .get_or_init(|| budget(std::env::var_os(BUDGET_VAR).as_deref()))
        .as_ref()
        .map_err(super::err)?;
    let Some(count) = count.filter(|_| has_tiles) else {
        return Ok(None);
    };
    let pool = POOL
        .get_or_init(|| DecodePool::new(count))
        .as_ref()
        .map_err(super::err)?;
    Ok(pool.admit_with_trace(
        policy,
        #[cfg(feature = "decode-test-hooks")]
        trace,
    ))
}

#[derive(Default)]
enum Active {
    #[default]
    Idle,
    Shared(NonZeroUsize),
    Borrowed,
}

struct DecodePool {
    workers: ThreadPool,
    active: Mutex<Active>,
}

impl DecodePool {
    fn new(count: NonZeroUsize) -> Result<Self, String> {
        let workers = ThreadPoolBuilder::new()
            .num_threads(count.get())
            .build()
            .map_err(|e| format!("could not start {BUDGET_VAR} decode pool: {e}"))?;
        Ok(Self {
            workers,
            active: Mutex::default(),
        })
    }

    #[cfg(test)]
    fn admit(&self, policy: Policy) -> Option<Admission<'_>> {
        self.admit_with_trace(
            policy,
            #[cfg(feature = "decode-test-hooks")]
            None,
        )
    }

    fn admit_with_trace(
        &self,
        policy: Policy,
        #[cfg(feature = "decode-test-hooks")] trace: Option<&super::decode_test_hooks::Trace>,
    ) -> Option<Admission<'_>> {
        let mut active = self.active.lock().unwrap();
        *active = match (policy, &*active) {
            (Policy::Shared, Active::Idle) => Active::Shared(NonZeroUsize::MIN),
            (Policy::Shared, Active::Shared(count)) => {
                Active::Shared(count.checked_add(1).expect("active decode scans overflow"))
            }
            (Policy::Borrow, Active::Idle) => Active::Borrowed,
            _ => return None,
        };
        #[cfg(feature = "decode-test-hooks")]
        if let Some(trace) = trace {
            trace.event("acquire");
        }
        Some(Admission {
            pool: self,
            #[cfg(feature = "decode-test-hooks")]
            trace: trace.cloned(),
        })
    }
}

pub(super) struct Admission<'a> {
    pool: &'a DecodePool,
    #[cfg(feature = "decode-test-hooks")]
    trace: Option<super::decode_test_hooks::Trace>,
}

impl Admission<'_> {
    pub(super) fn decode_window<T: Send>(
        &self,
        start: usize,
        end: usize,
        decode: impl Fn(usize) -> T + Send + Sync,
    ) -> VecDeque<T> {
        // Rayon can clamp the requested count to its platform maximum. Use
        // the actual number of background workers when sizing the window.
        let limit = self.pool.workers.current_num_threads().saturating_mul(2);
        let end = end.min(start.saturating_add(limit));
        // The indexed range preserves tile order, including error values.
        self.pool
            .workers
            .install(|| (start..end).into_par_iter().map(decode).collect())
    }
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        let mut active = self.pool.active.lock().unwrap();
        *active = match *active {
            Active::Shared(count) => {
                NonZeroUsize::new(count.get() - 1).map_or(Active::Idle, Active::Shared)
            }
            Active::Borrowed => Active::Idle,
            Active::Idle => unreachable!("decode admission released twice"),
        };
        #[cfg(feature = "decode-test-hooks")]
        if let Some(trace) = &self.trace {
            trace.event("release");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_parsing() {
        assert_eq!(budget(None).unwrap(), None);
        for (input, expected) in [("0", 0), ("2", 2), ("04", 4)] {
            assert_eq!(
                budget(Some(OsStr::new(input))).unwrap(),
                NonZeroUsize::new(expected)
            );
        }
        let overflow = format!("{}0", usize::MAX);
        for input in ["", "-1", "+1", " 2", "2 ", "1.5", "two", &overflow] {
            assert!(budget(Some(OsStr::new(input))).is_err(), "{input}");
        }
    }

    #[test]
    fn shared_and_borrow_admission() {
        let pool = DecodePool::new(NonZeroUsize::MIN).unwrap();
        assert!(pool.admit(Policy::Serial).is_none());
        let first = pool.admit(Policy::Shared).unwrap();
        let second = pool.admit(Policy::Shared).unwrap();
        assert!(pool.admit(Policy::Borrow).is_none());
        drop(first);
        assert!(pool.admit(Policy::Borrow).is_none());
        drop(second);
        let exclusive = pool.admit(Policy::Borrow).unwrap();
        assert!(pool.admit(Policy::Shared).is_none());
        assert!(pool.admit(Policy::Borrow).is_none());
        drop(exclusive);
        assert!(pool.admit(Policy::Shared).is_some());
        assert!(pool.admit(Policy::Borrow).is_some());
    }

    #[test]
    fn ordered_bounded_windows_with_deferred_errors() {
        let pool = DecodePool::new(NonZeroUsize::new(2).unwrap()).unwrap();
        assert_eq!(pool.workers.current_num_threads(), 2);
        let first = pool.admit(Policy::Shared).unwrap();
        let second = pool.admit(Policy::Shared).unwrap();
        let mut pending = first.decode_window(2, 7, |i| if i == 4 { Err(i) } else { Ok(i) });
        assert_eq!(pending.pop_front(), Some(Ok(2)));
        assert_eq!(second.decode_window(6, 7, |i| i), [6]);
        assert_eq!(pending, [Ok(3), Err(4), Ok(5)]);
    }
}
