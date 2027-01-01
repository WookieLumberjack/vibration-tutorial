//! The widgets' numbers, run natively (`cargo test -p vib-widgets`).

#[test]
fn the_version_is_the_workspace_s() {
    assert_eq!(vib_widgets::version(), env!("CARGO_PKG_VERSION"));
}

mod response_map {
    use vib_widgets::ResponseMap;

    #[test]
    fn the_poles_are_the_peaks_and_the_axis_the_response() {
        let m = ResponseMap::new(0.05);
        let p = m.poles();
        assert!((p[0] + 0.05).abs() < 1e-12 && (p[1] - (1.0f64 - 0.0025).sqrt()).abs() < 1e-12);
        assert!(m.gain(p[0] + 1e-6, p[1]) > 1e5, "the map peaks at the pole");
        // the slice is |H|k = 1/√((1 − r²)² + (2ζr)²)
        let s = m.slice(1.6, 321);
        for (j, h) in s.iter().enumerate() {
            let r: f64 = -1.6 + j as f64 / 320.0 * 3.2;
            let want = 1.0 / ((1.0 - r * r).powi(2) + (0.1 * r).powi(2)).sqrt();
            assert!((h - want).abs() <= 1e-12 * want, "at r = {r}");
        }
        assert!((m.peak() - 1.0 / (0.1 * (1.0f64 - 0.0025).sqrt())).abs() < 1e-9);
    }

    #[test]
    fn the_circle_cuts_the_axis_near_the_half_power_points() {
        for zeta in [0.01, 0.05, 0.1, 0.2] {
            let m = ResponseMap::new(zeta);
            let [lo, hi] = m.half_power()[..] else {
                panic!("a band at ζ = {zeta}")
            };
            let (sigma, wd) = (m.poles()[0], m.poles()[1]);
            let r = m.circle_radius();
            let half = (r * r - sigma * sigma).sqrt(); // where the circle crosses σ = 0
            assert!((half - zeta).abs() < 1e-12, "the crossings are ±ζ round ω_d");
            let err = ((wd - half - lo).abs()).max((wd + half - hi).abs());
            assert!(err < 1.4 * zeta * zeta, "ζ = {zeta}: {err}, second order in ζ");
            assert!(
                ((hi - lo) / (2.0 * zeta) - 1.0).abs() < 0.05,
                "the band is about 2ζ at ζ = {zeta}"
            );
        }
        assert!(ResponseMap::new(0.8).half_power().is_empty() && ResponseMap::new(0.8).circle_radius() == 0.0);
    }

    #[test]
    fn the_levels_band_the_map_darkest_at_the_poles() {
        let m = ResponseMap::new(0.2);
        let (cols, rows) = (100, 80);
        let levels = m.levels(-1.5, 0.5, 1.6, cols, rows, 14);
        assert_eq!(levels.len(), cols * rows);
        assert!(levels.iter().all(|&l| l < 14));
        let at = |s: f64, w: f64| {
            let i = ((s + 1.5) / 2.0 * cols as f64) as usize;
            let j = ((1.6 - w) / 3.2 * rows as f64) as usize;
            levels[j * cols + i]
        };
        assert!(at(-0.2, 0.98) > at(-1.4, 0.0) && at(-0.2, -0.98) == at(-0.2, 0.98));
    }

    #[test]
    fn the_readout_says_what_the_notes_do() {
        assert_eq!(
            ResponseMap::new(0.05).readout(),
            "Poles at −0.050 ± 0.999i (× ωₙ); peak |H|k = 10.0; half-power band 0.100 ωₙ, against 2ζ = 0.100: \
             twice the pole's distance from the axis."
        );
        assert!(
            ResponseMap::new(0.2)
                .readout()
                .contains("band 0.419 ωₙ, against 2ζ = 0.400")
        );
        assert_eq!(
            ResponseMap::new(1.5).readout(),
            "Poles on the real axis, at −0.382 and −2.618 (× ωₙ); no peak."
        );
        assert_eq!(
            (ResponseMap::new(0.05).zeta_text(), ResponseMap::new(0.2).zeta_text()),
            ("0.050".into(), "0.20".into())
        );
    }
}
