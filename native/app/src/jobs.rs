//! Work done off the frame, on a thread of its own: the one place the pages start threads (#950 B1).
//!
//! A page keeps a `Worker` for each kind of job it hands off. `ask` starts a job and makes it the newest: the job
//! before it is told to stop (`Tell::stopped`) and whatever it says from then on is dropped, so a page never shows
//! an answer to an older question. `heard` takes what the newest job has said so far, a frame at a time; `busy` says
//! whether it's still at work; `wait` blocks until it's done (a test, the parity check).
//!
//! *Working on it:* a job says what it found through `Tell::say` (a step of a fit, its result); it checks
//! `stopped()` where it can give up early. It must not touch the page: it gets what it needs moved in. The tests at
//! the end check the dropping and the waiting.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

/// What a job sends: which job it is, and a message, or None once it's done.
type Sent<M> = (u64, Option<M>);

/// A kind of job a page hands off, the newest one's messages kept.
pub struct Worker<M: Send + 'static> {
    tx: Sender<Sent<M>>,
    rx: Receiver<Sent<M>>,
    newest: u64,
    busy: bool,
    stop: Arc<AtomicBool>,
}

/// A job's line back to its page.
pub struct Tell<M> {
    id: u64,
    tx: Sender<Sent<M>>,
    stop: Arc<AtomicBool>,
}

impl<M> Tell<M> {
    /// Say `m` to the page (dropped there if a newer job's been asked); whether the job is still wanted.
    pub fn say(&self, m: M) -> bool {
        let _ = self.tx.send((self.id, Some(m))); // the page may be gone
        !self.stopped()
    }

    /// Whether a newer job has been asked (or the page has gone): this one may give up.
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
}

impl<M> Drop for Tell<M> {
    fn drop(&mut self) {
        let _ = self.tx.send((self.id, None));
    }
}

impl<M: Send + 'static> Default for Worker<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Send + 'static> Worker<M> {
    pub fn new() -> Self {
        let (tx, rx) = channel();
        Self {
            tx,
            rx,
            newest: 0,
            busy: false,
            stop: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Start `job` on a thread of its own, the newest: the last one is told to stop and goes unheard.
    pub fn ask(&mut self, job: impl FnOnce(&Tell<M>) + Send + 'static) {
        self.stop.store(true, Ordering::Relaxed);
        self.stop = Arc::new(AtomicBool::new(false));
        self.newest += 1;
        self.busy = true;
        let tell = Tell {
            id: self.newest,
            tx: self.tx.clone(),
            stop: self.stop.clone(),
        };
        std::thread::spawn(move || job(&tell));
    }

    /// Stop the newest job and hear no more from it.
    pub fn cancel(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.newest += 1;
        self.busy = false;
    }

    /// Whether the newest job is still at work.
    pub fn busy(&self) -> bool {
        self.busy
    }

    /// What the newest job has said since last heard, in order; an older job's dropped.
    pub fn heard(&mut self) -> Vec<M> {
        let mut out = Vec::new();
        while let Ok(sent) = self.rx.try_recv() {
            self.take(sent, &mut out);
        }
        out
    }

    /// Block until the newest job is done: all it said since last heard.
    pub fn wait(&mut self) -> Vec<M> {
        let mut out = self.heard();
        while self.busy {
            match self.rx.recv() {
                Ok(sent) => self.take(sent, &mut out),
                Err(_) => break,
            }
        }
        out
    }

    fn take(&mut self, (id, m): Sent<M>, out: &mut Vec<M>) {
        if id != self.newest {
            return;
        }
        match m {
            Some(m) => out.push(m),
            None => self.busy = false,
        }
    }
}

impl<M: Send + 'static> Drop for Worker<M> {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn the_newest_answer_is_kept_and_an_older_dropped() {
        let mut w = Worker::new();
        let (go, wait) = channel::<()>();
        w.ask(move |t| {
            let _ = wait.recv(); // held until the newer one's been asked
            t.say("old");
        });
        w.ask(|t| {
            t.say("new");
        });
        assert_eq!(w.wait(), vec!["new"]);
        go.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        assert!(w.heard().is_empty(), "the old answer dropped");
        assert!(!w.busy());
    }

    #[test]
    fn an_older_job_is_told_to_stop() {
        let mut w = Worker::<u32>::new();
        let (seen, saw) = channel();
        w.ask(move |t| {
            while !t.stopped() {
                std::thread::sleep(Duration::from_millis(1));
            }
            seen.send(()).unwrap();
        });
        assert!(w.busy());
        w.ask(|t| {
            t.say(1);
        });
        saw.recv_timeout(Duration::from_secs(5)).expect("the first job stopped");
        assert_eq!(w.wait(), vec![1]);
    }

    #[test]
    fn steps_are_heard_in_order_and_cancel_hears_no_more() {
        let mut w = Worker::new();
        w.ask(|t| {
            for i in 0..3 {
                t.say(i);
            }
        });
        assert_eq!(w.wait(), vec![0, 1, 2]);
        w.ask(|t| {
            std::thread::sleep(Duration::from_millis(20));
            t.say(9);
        });
        w.cancel();
        assert!(!w.busy());
        std::thread::sleep(Duration::from_millis(40));
        assert!(w.heard().is_empty());
    }
}
