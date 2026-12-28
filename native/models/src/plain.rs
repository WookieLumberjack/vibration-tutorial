//! The trials' plain form: how a page's state reads from the JSON `course/native_data.py` exports
//! (`native/data/<page>.json`, `core/plain.py`'s form), with the `serde` feature (#950 B1).
//!
//! A state type derives `Deserialize` with `serde(default)`, so a field the export leaves out takes the state's
//! default; a field it doesn't know is ignored. An enum is written either by its name ("VISCOUS", read by the
//! type's `from_name`) or by its place in a list (0, 1, …): `plain_by_name!` and `plain_by_index!` give it the
//! `Deserialize` that reads that form, and an unknown name or place is an error, not a quiet default. A field
//! that needs more (a unit, a pair) takes `serde(deserialize_with = …)`.
//!
//! *Working on it:* the app's `data::trial` reads a trial with this and panics on a bad one (the export and the
//! port disagree); `tests/main.rs`' page tests build every page, so every trial is read there.

/// An enum variant's name as the Python's enum spells it: `TwoStage` → `TWO_STAGE`.
pub fn python_name(debug: &str) -> String {
    let mut out = String::new();
    for (i, c) in debug.chars().enumerate() {
        if c.is_uppercase() && i > 0 {
            out.push('_');
        }
        out.extend(c.to_uppercase());
    }
    out
}

/// `Deserialize` for an enum the export writes by its name, through `from` (a `fn(&str) -> Option<Self>`), or, as
/// `all LIST` or `[A, B, …]`, by the Python's name for each (`python_name`).
#[macro_export]
macro_rules! plain_by_name {
    ($t:ty, [$($v:expr),+ $(,)?]) => {
        $crate::plain_by_name!($t, all [$($v),+]);
    };
    ($t:ty, all $all:expr) => {
        $crate::plain_by_name!($t, |n: &str| $all.into_iter().find(|v| $crate::plain::python_name(&format!("{v:?}")) == n));
    };
    ($t:ty, $from:expr) => {
        #[cfg(feature = "serde")]
        impl<'de> serde::Deserialize<'de> for $t {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> core::result::Result<Self, D::Error> {
                let name = <String as serde::Deserialize>::deserialize(d)?;
                ($from)(name.as_str())
                    .ok_or_else(|| serde::de::Error::custom(format!("not a {}: {name}", stringify!($t))))
            }
        }
    };
}

/// `Deserialize` for an enum the export writes by its place in `[first, second, …]` (0, 1, …).
#[macro_export]
macro_rules! plain_by_index {
    ($t:ty, [$($v:expr),+ $(,)?]) => {
        #[cfg(feature = "serde")]
        impl<'de> serde::Deserialize<'de> for $t {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> core::result::Result<Self, D::Error> {
                let i = <u64 as serde::Deserialize>::deserialize(d)?;
                let all = [$($v),+];
                usize::try_from(i)
                    .ok()
                    .and_then(|i| all.get(i).copied())
                    .ok_or_else(|| serde::de::Error::custom(format!("not a {}: {i}", stringify!($t))))
            }
        }
    };
}
