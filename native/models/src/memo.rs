//! A value worked out from a key and kept until the key changes (#950 B6, P-2): for what a page shows every frame
//! from a model that changes only when the reader changes it (Jeffcott's rest frequencies, Torsional's modes, the
//! Virtual modal test's exact FRF), so a frame compares the key rather than solving again.
//!
//! Working on it: the key is the whole input, compared by value (`PartialEq`), so a change anywhere in it, by any
//! path, works the value out again; nothing has to remember to clear it. The unit tests below check that.

/// The last key and the value worked out from it.
#[derive(Clone, Debug, Default)]
pub struct Memo<K, V> {
    kept: Option<(K, V)>,
}

impl<K: PartialEq + Clone, V> Memo<K, V> {
    pub fn new() -> Self {
        Self { kept: None }
    }

    /// The value for `key`: the one kept if `key` is the last one asked, else `work(key)`, kept.
    pub fn get(&mut self, key: &K, work: impl FnOnce(&K) -> V) -> &V {
        if self.kept.as_ref().is_none_or(|(k, _)| k != key) {
            self.kept = Some((key.clone(), work(key)));
        }
        &self.kept.as_ref().expect("just kept").1
    }
}

#[cfg(test)]
mod tests {
    use super::Memo;

    #[test]
    fn it_works_a_value_out_once_a_key() {
        let mut memo: Memo<Vec<f64>, f64> = Memo::new();
        let mut worked = 0;
        let mut sum = |k: &Vec<f64>| {
            worked += 1;
            k.iter().sum()
        };
        assert_eq!(*memo.get(&vec![1.0, 2.0], &mut sum), 3.0);
        assert_eq!(*memo.get(&vec![1.0, 2.0], &mut sum), 3.0);
        assert_eq!(*memo.get(&vec![1.0, 5.0], &mut sum), 6.0);
        assert_eq!(*memo.get(&vec![1.0, 2.0], &mut sum), 3.0, "only the last key is kept");
        assert_eq!(worked, 3);
    }
}
