//! The trials' plain form: how a page's state reads from the JSON `course/native_data.py` exports
//! (`native/data/<page>.json`, `core/plain.py`'s form), with the `serde` feature (#950 B1).
//!
//! A state type derives `Deserialize` with `serde(default, deny_unknown_fields)`, so a field the export leaves out
//! takes the state's default, and a key it doesn't know is an error (#950 R3-4: `"static"` and `"fn"` were dropped
//! quietly): a Python name Rust can't spell takes `serde(rename = …)`, and a field the page reads from the trial
//! itself `serde(deserialize_with = "crate::plain::ignored")`. An enum is written either by its name ("VISCOUS", read by the
//! type's `from_name`) or by its place in a list (0, 1, …): `plain_by_name!` and `plain_by_index!` give it the
//! `Deserialize` that reads that form, and an unknown name or place is an error, not a quiet default. A field
//! that needs more (a unit, a pair) takes `serde(deserialize_with = …)`.
//!
//! *Working on it:* the app's `data::trial` reads a trial with this and panics on a bad one (the export and the
//! port disagree); `tests/main.rs`' page tests build every page, so every trial is read there.

/// A field the page reads from the trial itself (`data::trial`'s caller): its value passed over, the field left at
/// its default, so `deny_unknown_fields` still knows the key.
#[cfg(feature = "serde")]
pub fn ignored<'de, D: serde::Deserializer<'de>, T: Default>(d: D) -> Result<T, D::Error> {
    <serde::de::IgnoredAny as serde::Deserialize>::deserialize(d)?;
    Ok(T::default())
}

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
