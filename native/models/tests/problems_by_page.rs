//! `problems::ask`: every page's problems asked by its attribute, each a number or a choice with a reason for each
//! wrong one, or a spec.

use vib_models::problems::{PAGES, ask, problem_keys};

#[test]
fn every_pages_problems_are_asked_by_its_attribute() {
    assert_eq!(PAGES.len(), 39);
    let mut asked = 0;
    for page in PAGES {
        let keys = problem_keys(page);
        assert!(keys.len() >= 6, "{page} has {} problems", keys.len());
        for key in keys {
            let q = ask(page, key, 1).unwrap_or_else(|| panic!("{page}: {key} isn't asked"));
            assert!(!q.prompt.is_empty() && !q.solution.is_empty(), "{page}: {key}");
            if !q.choices.is_empty() {
                assert!(
                    (q.answer as usize) < q.choices.len(),
                    "{page}: {key}'s answer is a choice"
                );
                assert!(q.why.is_empty() || q.why.len() == q.choices.len(), "{page}: {key}");
            }
            asked += 1;
        }
    }
    assert!(asked > 400, "{asked} problems");
    assert!(ask("sdof_page", "no-such-problem", 1).is_none());
    assert!(problem_keys("glossary").is_empty());
}
