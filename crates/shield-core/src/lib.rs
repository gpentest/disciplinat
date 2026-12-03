//! Types communs : scores, bandes de risque, actions, événements.
//!
//! Les bandes reprennent l'étude (§6) : 0-20 normal, 21-40 ambigu,
//! 41-60 potentiellement sensible, 61-80 probablement inapproprié,
//! 81-100 fortement explicite.

/// Score de risque entier, toujours compris entre 0 et 100.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RiskScore(u8);

impl RiskScore {
    /// Construit un score à partir d'une probabilité 0.0-1.0 (bornée).
    pub fn from_probability(p: f32) -> Self {
        let p = if p.is_nan() { 0.0 } else { p.clamp(0.0, 1.0) };
        RiskScore((p * 100.0).round() as u8)
    }

    pub fn value(self) -> u8 {
        self.0
    }

    pub fn band(self) -> RiskBand {
        match self.0 {
            0..=20 => RiskBand::Normal,
            21..=40 => RiskBand::Ambiguous,
            41..=60 => RiskBand::PotentiallySensitive,
            61..=80 => RiskBand::LikelyInappropriate,
            _ => RiskBand::StronglyExplicit,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RiskBand {
    Normal,
    Ambiguous,
    PotentiallySensitive,
    LikelyInappropriate,
    StronglyExplicit,
}

/// Action de protection, de la plus légère à la plus forte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Action {
    None,
    LightBlur,
    Mask,
    Block,
    BlockAndAlert,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bands_follow_the_study() {
        assert_eq!(RiskScore::from_probability(0.20).band(), RiskBand::Normal);
        assert_eq!(RiskScore::from_probability(0.21).band(), RiskBand::Ambiguous);
        assert_eq!(RiskScore::from_probability(0.60).band(), RiskBand::PotentiallySensitive);
        assert_eq!(RiskScore::from_probability(0.61).band(), RiskBand::LikelyInappropriate);
        assert_eq!(RiskScore::from_probability(0.81).band(), RiskBand::StronglyExplicit);
    }

    #[test]
    fn probability_is_clamped() {
        assert_eq!(RiskScore::from_probability(-1.0).value(), 0);
        assert_eq!(RiskScore::from_probability(2.0).value(), 100);
        assert_eq!(RiskScore::from_probability(f32::NAN).value(), 0);
    }
}
