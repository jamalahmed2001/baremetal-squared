//! VICTORY_PASS_GROUP (default on): one CB per submission; =0 restores PASSES_PER_BUFFER chops.

use std::sync::OnceLock;

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_PASS_GROUP") {
        Ok(v) if v.trim() == "0" => false,
        _ => true,
    })
}

pub fn passes_per_buffer(configured: usize) -> usize {
    if enabled() {
        0
    } else {
        configured
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn pass_group_packs_whole_submission_when_enabled() {
        assert_eq!(effective(true, 8), 0);
        assert_eq!(effective(false, 8), 8);
        assert_eq!(effective(false, 0), 0);
    }

    fn effective(group: bool, configured: usize) -> usize {
        if group {
            0
        } else {
            configured
        }
    }
}
