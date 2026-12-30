//! A model that gives its memory back when nobody has used it for a while, and loads
//! again when it is needed. The rest of the app never sees the difference.

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use paratype_core_sys::{CoreError, Engine, FlowEngine};

pub(crate) trait Loadable: Sized {
    fn load(path: &str) -> Result<Self, CoreError>;
}

impl Loadable for Engine {
    fn load(path: &str) -> Result<Self, CoreError> {
        Self::open(path)
    }
}

impl Loadable for FlowEngine {
    fn load(path: &str) -> Result<Self, CoreError> {
        Self::open(path)
    }
}

pub(crate) struct Sleeper<T> {
    path: String,
    awake: Mutex<Option<Arc<T>>>,
    used: Mutex<Instant>,
}

fn locked<V>(mutex: &Mutex<V>) -> MutexGuard<'_, V> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<T: Loadable> Sleeper<T> {
    pub(crate) fn open(path: &str) -> Result<Arc<Self>, String> {
        let model = T::load(path).map_err(|e| e.to_string())?;
        Ok(Arc::new(Self {
            path: path.to_string(),
            awake: Mutex::new(Some(Arc::new(model))),
            used: Mutex::new(Instant::now()),
        }))
    }

    /// A model that loads on the first `get`.
    pub(crate) fn asleep_at(path: &str) -> Arc<Self> {
        Arc::new(Self {
            path: path.to_string(),
            awake: Mutex::new(None),
            used: Mutex::new(Instant::now()),
        })
    }

    pub(crate) fn is_for(&self, path: &str) -> bool {
        self.path == path
    }

    /// The model, loaded first if it was asleep. Callers that arrive while it loads
    /// wait for the same copy. Can take seconds: call off the UI thread.
    pub(crate) fn get(&self) -> Result<Arc<T>, String> {
        let mut awake = locked(&self.awake);
        let model = if let Some(model) = awake.as_ref() {
            Arc::clone(model)
        } else {
            let started = Instant::now();
            let model = Arc::new(T::load(&self.path).map_err(|e| e.to_string())?);
            eprintln!(
                "[paratype] model awake: {} in {:.0}ms",
                self.name(),
                started.elapsed().as_secs_f64() * 1000.0
            );
            *awake = Some(Arc::clone(&model));
            model
        };
        self.touch();
        Ok(model)
    }

    /// The model if it is loaded and free to ask about. Never waits.
    pub(crate) fn peek(&self) -> Option<Arc<T>> {
        self.awake.try_lock().ok()?.clone()
    }

    /// True only when it certainly is not loaded, nor being loaded.
    pub(crate) fn asleep(&self) -> bool {
        self.awake.try_lock().is_ok_and(|awake| awake.is_none())
    }

    /// Counts as use, for as long as a recording that will need the model is running.
    pub(crate) fn touch(&self) {
        *locked(&self.used) = Instant::now();
    }

    /// Takes the model out of memory after `limit` without use. Never waits, and never
    /// interrupts work: a model somebody still holds stays. The caller drops the
    /// returned model away from the UI thread.
    pub(crate) fn rest(&self, limit: Duration) -> Option<Arc<T>> {
        if locked(&self.used).elapsed() < limit {
            return None;
        }
        let mut awake = self.awake.try_lock().ok()?;
        if awake.as_ref().is_some_and(|m| Arc::strong_count(m) > 1) {
            drop(awake);
            self.touch();
            return None;
        }
        let model = awake.take()?;
        eprintln!("[paratype] model asleep: {}", self.name());
        Some(model)
    }

    fn name(&self) -> &str {
        let name = Path::new(&self.path).file_name();
        name.and_then(|n| n.to_str()).unwrap_or("model")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static LOADS: AtomicUsize = AtomicUsize::new(0);

    struct Fake;

    impl Loadable for Fake {
        fn load(_: &str) -> Result<Self, CoreError> {
            LOADS.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(20));
            Ok(Self)
        }
    }

    #[test]
    fn sleeps_only_when_idle_and_unused_and_wakes_once() {
        let model = Sleeper::<Fake>::open("m.gguf").unwrap();
        assert!(
            model.rest(Duration::from_secs(60)).is_none(),
            "used just now"
        );

        let busy = model.get().unwrap();
        assert!(model.rest(Duration::ZERO).is_none(), "somebody is using it");
        drop(busy);
        assert!(model.rest(Duration::ZERO).is_some());
        assert!(model.asleep() && model.peek().is_none());

        // A preview, a warm-up and a dictation at once must not load three copies.
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| model.get().unwrap());
            }
        });
        assert_eq!(LOADS.load(Ordering::SeqCst), 2);
        assert!(!model.asleep());
    }
}
