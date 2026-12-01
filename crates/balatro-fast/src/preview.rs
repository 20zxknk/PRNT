//! Leak-free exact subset score previewer using jackdaw-core's RollBound::Low/High engine.
//!
//! Zero-leak guarantees:
//! 1. Subsets containing any face-down card (`Facing::Back`) are NOT scored; their preview
//!    features stay zero except `contains_face_down = 1.0`.
//! 2. `RollBound::Low` and `RollBound::High` never read from the run's PRNG for chance checks,
//!    and we run on a reusable scratch clone so the live `Game` state is never mutated.
//! 3. Face-down HELD cards are removed from the scratch hand before scoring, so held-card
//!    effects (Steel, Baron, Shoot the Moon, Raised Fist, Blackboard, Mime...) cannot reveal
//!    their identity through the preview score.

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::Facing;
use jackdaw_core::game::Game;
use jackdaw_core::hand_eval::HandType;
use jackdaw_core::rng::RollBound;
use jackdaw_core::state::Phase;
use jackdaw_data::centers;

use crate::constants::{D_PREVIEW, HAND_WINDOW, NUM_SUBSETS, SUBSETS};

/// True if the current hand/jokers can produce a different score between RollBound::Low and High.
fn has_stochastic_scoring(game: &Game) -> bool {
    let hand = game.gs.areas.hand();
    for c in hand.iter() {
        if c.facing == Facing::Front && c.center == centers::M_LUCKY {
            return true;
        }
    }
    for j in game.gs.areas.jokers().iter() {
        if j.debuff || j.facing == Facing::Back {
            continue;
        }
        if matches!(
            j.center,
            centers::J_BLOODSTONE
                | centers::J_SPACE
                | centers::J_MISPRINT
                | centers::J_BUSINESS
                | centers::J_RESERVED_PARKING
                | centers::J_8_BALL
                | centers::J_GROS_MICHEL
                | centers::J_CAVENDISH
        ) {
            return true;
        }
    }
    false
}

/// Compute leak-free exact play previews for all legal subsets in `0..NUM_SUBSETS`.
///
/// Writes `NUM_SUBSETS * D_PREVIEW` floats into `out` (zero-initialized first).
/// Only active in `Phase::SelectingHand` when `hands_left > 0` and `!zero_previews`.
pub fn compute_play_previews(
    game: &Game,
    scratch: &mut Game,
    forced_card: Option<usize>,
    zero_previews: bool,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), NUM_SUBSETS * D_PREVIEW);
    out.fill(0.0);

    if zero_previews
        || game.gs.phase != Phase::SelectingHand
        || game.gs.current_round.hands_left <= 0.0
    {
        return;
    }

    let hand = game.gs.areas.hand();
    let n_hand = hand.len().min(HAND_WINDOW);
    if n_hand == 0 {
        return;
    }

    // Bitmask of face-down cards within the 10-card window.
    let mut face_down_mask: u16 = 0;
    for i in 0..n_hand {
        if hand[i].facing == Facing::Back {
            face_down_mask |= 1u16 << i;
        }
    }

    // Any face-down card anywhere in hand (also beyond the window) must be hidden from scoring.
    // Scratch-hand positions after removing them: `remap[i]` for face-up card `i`.
    let any_face_down = hand.iter().any(|c| c.facing == Facing::Back);
    let mut remap = [0usize; HAND_WINDOW];
    {
        let mut k = 0usize;
        for i in 0..n_hand {
            remap[i] = k;
            if hand[i].facing != Facing::Back {
                k += 1;
            }
        }
    }

    let forced_bit: u16 = match forced_card {
        Some(f) if f < HAND_WINDOW => 1u16 << f,
        Some(_) => return, // Forced card is outside window; no window play is legal.
        None => 0,
    };

    let target = game.gs.blind.as_ref().map_or(1.0, |b| b.chips.max(1.0));
    let remaining = (target - game.gs.chips).max(1.0);
    let check_high = has_stochastic_scoring(game);
    let start_dollars = game.gs.dollars;

    let mut sel_buf: Vec<usize> = Vec::with_capacity(5);
    let mut scores_lo = [f64::NEG_INFINITY; NUM_SUBSETS];
    let mut valid_scored_count = 0usize;
    let mut max_score_lo = f64::NEG_INFINITY;

    let subsets = &*SUBSETS;
    for (s_idx, entry) in subsets.iter().enumerate() {
        if usize::from(entry.max_idx) >= n_hand {
            continue;
        }
        if forced_bit != 0 && (entry.bitmask & forced_bit) == 0 {
            continue;
        }

        let row = &mut out[s_idx * D_PREVIEW..(s_idx + 1) * D_PREVIEW];
        row[11] = f32::from(entry.len) / 5.0;

        // Strictly refuse to preview any subset containing a face-down card (zero-leak guarantee).
        if (entry.bitmask & face_down_mask) != 0 {
            row[13] = 1.0; // contains_face_down
            continue;
        }

        sel_buf.clear();
        for &c in &entry.cards[..usize::from(entry.len)] {
            let c = usize::from(c);
            sel_buf.push(if any_face_down { remap[c] } else { c });
        }
        let prep = |scratch: &mut Game| {
            scratch.clone_from(game);
            if any_face_down {
                scratch
                    .gs
                    .areas
                    .retain(AreaId::Hand, |c| c.facing != Facing::Back);
            }
        };

        // Low roll bound (deterministic floor, zero RNG reads).
        prep(scratch);
        scratch.set_roll_bound(Some(RollBound::Low));
        let action = Action::PlayHand(sel_buf.clone());
        if scratch.step_in_place(&action).is_err() {
            continue;
        }
        let Some(ls_lo) = scratch.gs.sim.last_score else {
            continue;
        };
        let score_lo = ls_lo.total.max(0.0);
        let chips_lo = ls_lo.chips.max(0.0);
        let mult_lo = ls_lo.mult.max(0.0);
        let delta_dollars_lo = (scratch.gs.dollars - start_dollars) as f32;
        let hand_type_i = ls_lo.hand_type.index() as f32;
        let debuffed_play = if ls_lo.debuffed { 1.0 } else { 0.0 };

        let score_hi = if check_high {
            prep(scratch);
            scratch.set_roll_bound(Some(RollBound::High));
            if scratch.step_in_place(&action).is_ok() {
                scratch
                    .gs
                    .sim
                    .last_score
                    .map_or(score_lo, |s| s.total.max(score_lo))
            } else {
                score_lo
            }
        } else {
            score_lo
        };

        scores_lo[s_idx] = score_lo;
        valid_scored_count += 1;
        if score_lo > max_score_lo {
            max_score_lo = score_lo;
        }

        let ratio = (score_lo / remaining).clamp(0.0, 4.0) as f32;
        row[0] = (1.0 + score_lo).ln() as f32 / 15.0; // scaled log score_lo
        row[1] = (1.0 + score_hi).ln() as f32 / 15.0; // scaled log score_hi
        row[2] = ratio; // fraction of remaining blind cleared (capped at 4.0)
        row[3] = if score_lo >= remaining { 1.0 } else { 0.0 }; // guaranteed clear
        row[4] = if score_hi >= remaining { 1.0 } else { 0.0 }; // possible clear on high roll
        row[5] = (1.0 + chips_lo).ln() as f32 / 10.0;
        row[6] = (1.0 + mult_lo).ln() as f32 / 10.0;
        row[7] = (delta_dollars_lo / 10.0).clamp(-2.0, 5.0);
        row[8] = if score_hi > score_lo + 0.5 { 1.0 } else { 0.0 }; // has_rng_spread
        row[9] = debuffed_play;
        row[10] = (hand_type_i + 1.0) / (HandType::ALL.len() as f32);
        // row[11] already set to len / 5.0
        row[12] = if score_lo > 0.0 {
            ((score_lo / target.max(1.0)).ln_1p() as f32).clamp(0.0, 5.0) / 5.0
        } else {
            0.0
        };
        // row[13] = 0.0 (no face-down card)
    }

    // Second pass: relative rank & max-score indicator across legal scored subsets.
    if valid_scored_count > 0 && max_score_lo >= 0.0 {
        let log_max = (1.0 + max_score_lo).ln().max(1e-6);
        for (s_idx, &sc) in scores_lo.iter().enumerate() {
            if sc.is_finite() {
                let row = &mut out[s_idx * D_PREVIEW..(s_idx + 1) * D_PREVIEW];
                row[14] = ((1.0 + sc).ln() / log_max) as f32; // relative log-score vs best play
                row[15] = if (sc - max_score_lo).abs() <= 1e-3 {
                    1.0
                } else {
                    0.0
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::run::RunSpec;
    use jackdaw_data::center_by_key;

    fn selecting_hand_game() -> Game {
        let mut g = Game::new_run(&RunSpec {
            back: center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "LEAKTEST".to_string(),
            challenge: None,
        })
        .unwrap();
        g.step_in_place(&Action::SelectBlind).unwrap();
        assert_eq!(g.gs.phase, Phase::SelectingHand);
        g
    }

    fn previews(game: &Game) -> Vec<f32> {
        let mut scratch = game.clone();
        let mut out = vec![0.0f32; NUM_SUBSETS * D_PREVIEW];
        compute_play_previews(game, &mut scratch, None, false, &mut out);
        out
    }

    /// A face-down held card's enhancement must not change any preview row.
    #[test]
    fn face_down_held_steel_does_not_leak() {
        let mut plain = selecting_hand_game();
        let last = plain.gs.areas.hand().len() - 1;
        plain.gs.areas.get_mut(AreaId::Hand).get_mut(last).unwrap().facing = Facing::Back;
        let mut steel = plain.clone();
        steel
            .gs
            .areas
            .get_mut(AreaId::Hand)
            .get_mut(last)
            .unwrap()
            .set_ability(centers::M_STEEL, 0.0);

        // Sanity: face-up, the Steel card does change scores of plays that hold it.
        let mut steel_up = steel.clone();
        steel_up.gs.areas.get_mut(AreaId::Hand).get_mut(last).unwrap().facing = Facing::Front;
        let mut plain_up = plain.clone();
        plain_up.gs.areas.get_mut(AreaId::Hand).get_mut(last).unwrap().facing = Facing::Front;
        assert_ne!(previews(&steel_up), previews(&plain_up), "Steel should matter face up");

        let (a, b) = (previews(&plain), previews(&steel));
        assert!(a.iter().any(|&x| x > 0.0), "some face-up subsets are scored");
        assert_eq!(a, b, "face-down held Steel leaked into previews");
    }
}
