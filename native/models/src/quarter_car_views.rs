//! What each of the Quarter-car page's panels shows (`view_models/quarter_car.py`), worked out from the run and the
//! state, no drawing: the car on its road (`car_picture`), the forces on the body (`free_body`), the trace, the
//! readout, the PSDs tab (`psd_view`), the Trade-off tab (`trade_view`) and the Half car tab (`half_view`).
//!
//! Working on it: each mirrors its Python function, texts included; `tests/quarter_car_views.rs` holds them to the
//! golden fixture (`quarter_car_views`).

use crate::Result;
use crate::free_body::{Arrow, ArrowScale, FreeBody, Outline, arrow, force, fsum};
use crate::live_car::{CHANNELS, COLUMNS, LiveCar, UNITS};
use crate::numeric::{searchsorted, trapezoid};
use crate::plot::Curve;
use crate::quarter_car::{Car, DS, Road, response, tradeoff};
use crate::quarter_car_trials::{BODY, CarState, TRAVEL, TYRE, car, half_car, modes, road};
use crate::seismic::geomspace;
use crate::text::{fmt, number};

pub const DAMPERS_COUNT: usize = 48; // the Trade-off's dampers, 150 to 10 000 N·s/m
pub const SPRING_FACTORS: [f64; 4] = [0.5, 1.0, 2.0, 4.0]; // its springs, × the car's
pub const PSD_BAND: (f64, f64) = (0.3, 60.0); // Hz: the theory's grid
pub const TRACE_SPAN: f64 = 5.0; // s of trace
pub const COUNTED: f64 = 10.0; // s counted before the Trade-off draws the drive's point
pub const SWING: f64 = 0.3; // the largest height drawn, in the drawing's units
pub const BEHIND: f64 = 2.0; // m of road drawn behind the rearmost wheel
// the drawing's heights at rest (its units) and half widths (m along the road)
pub const TYRE_H: f64 = 0.45;
pub const WHEEL_H: f64 = 0.3;
pub const SUSP_H: f64 = 0.7;
pub const BODY_H: f64 = 0.45;
pub const WHEEL_HALF: f64 = 0.3;
pub const OVERHANG: f64 = 0.6;
pub const LEG: f64 = 0.15; // the suspension's spring and damper either side of the wheel's middle

fn sig(x: f64) -> String {
    number(x, 3)
}

fn col(name: &str) -> usize {
    COLUMNS.iter().position(|c| *c == name).expect("a column")
}

/// The Trade-off's dampers (`DAMPERS`).
pub fn dampers() -> Vec<f64> {
    geomspace(150.0, 10e3, DAMPERS_COUNT)
}

// ------------------------------------------------------------------ the car drawn

#[derive(Clone, Debug, PartialEq)]
pub struct CarPicture {
    pub road: Curve,  // the road's profile, x along it (m, the body's middle at 0), heights drawn
    pub tyres: Curve, // each tire's spring, NaN between
    pub springs: Curve,
    pub dampers: Curve,
    pub wheels: Vec<[f64; 4]>,          // (x0, y0, x1, y1)
    pub body: Curve,                    // its outline, closed (a parallelogram once it pitches)
    pub rest: Curve,                    // the body's rest level, dashed
    pub spots: Vec<(String, f64, f64)>, // the grips: (name, x, y)
    pub values: Vec<(String, String)>,  // what each grip's label says
    pub x_range: (f64, f64),
}

/// `np.linspace(a, b, n)`.
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let step = (b - a) / (n - 1) as f64;
    (0..n)
        .map(|i| if i == n - 1 { b } else { a + step * i as f64 })
        .collect()
}

/// A spring stood on end at x, from y0 up to y1, with straight leads.
fn zigzag(x: f64, y0: f64, y1: f64, coils: usize, amp: f64) -> (Vec<f64>, Vec<f64>) {
    let lead = 0.12 * (y1 - y0);
    let inner = linspace(y0 + lead, y1 - lead, 2 * coils + 1);
    let mut ys = vec![y0, y0 + lead];
    ys.extend_from_slice(&inner[1..inner.len() - 1]);
    ys.extend([y1 - lead, y1]);
    let mut xs = vec![x, x];
    xs.extend((0..2 * coils - 1).map(|j| if j % 2 == 0 { x + amp } else { x - amp }));
    xs.extend([x, x]);
    (xs, ys)
}

/// A dashpot stood on end at x: its cylinder on y0, its rod down from y1, NaN between the pieces.
fn dashpot(x: f64, y0: f64, y1: f64, rest: f64) -> (Vec<f64>, Vec<f64>) {
    let w = 0.07;
    let (c0, c1) = (y0 + 0.15 * rest, y0 + 0.7 * rest);
    let piston = (y1 - 0.5 * rest).max(c0 + 0.05 * rest).min(c1 - 0.02 * rest);
    let n = f64::NAN;
    (
        vec![
            x,
            x,
            n,
            x - w,
            x - w,
            x + w,
            x + w,
            n,
            x - 0.8 * w,
            x + 0.8 * w,
            n,
            x,
            x,
        ],
        vec![y0, c0, n, c1, c0, c0, c1, n, piston, piston, n, piston, y1],
    )
}

/// Where each wheel is along the road (m), the body's middle at 0.
pub fn wheel_places(run: &LiveCar) -> Vec<f64> {
    match run.half {
        None => vec![0.0],
        Some(h) => vec![h.front, -h.rear],
    }
}

/// The record's sample at `at` (None: the last); -1 as `None` before a step.
fn sample_at(run: &LiveCar, at: Option<f64>) -> Option<usize> {
    let size = run.record.len();
    if size == 0 {
        return None;
    }
    Some(match at {
        None => size - 1,
        Some(at) => searchsorted(&run.record.t, at).min(size - 1),
    })
}

/// The road around the car at sample i: (x along it from the front wheel, height), a knot every `DS`.
fn road_now(run: &LiveCar, i: Option<usize>) -> (Vec<f64>, Vec<f64>) {
    let places = wheel_places(run);
    let lowest = places.iter().fold(f64::INFINITY, |a, b| a.min(*b));
    let behind = ((places[0] - lowest + BEHIND) / DS).round_ties_even() as usize;
    let zf = col("z_f");
    let (past, later): (Vec<f64>, Vec<f64>) = match i {
        Some(i) => (
            (i.saturating_sub(behind)..=i).map(|k| run.record.row(k)[zf]).collect(),
            (i + 1..run.record.len()).map(|k| run.record.row(k)[zf]).collect(),
        ),
        None => (vec![0.0], vec![]),
    };
    let start = past.len() as f64 - 1.0;
    let z: Vec<f64> = past.into_iter().chain(later).chain(run.ahead()).collect();
    let x = (0..z.len()).map(|k| DS * (k as f64 - start)).collect();
    (x, z)
}

/// The largest height to draw now (m): the road in view, the wheels and the body.
pub fn peak(run: &LiveCar, at: Option<f64>) -> f64 {
    let i = sample_at(run, at);
    let (_, z) = road_now(run, i);
    let mut largest = z.iter().fold(0.0f64, |a, b| a.max(b.abs()));
    if let Some(i) = i {
        let y = run.record.row(i);
        for name in ["x_G", "x_f", "x_r"] {
            largest = largest.max(y[col(name)].abs());
        }
    }
    largest
}

/// The car on its road at `at` (None: now), heights `gain` drawing units a meter.
pub fn car_picture(run: &LiveCar, gain: f64, at: Option<f64>) -> CarPicture {
    let i = sample_at(run, at);
    let places = wheel_places(run);
    let (x, z) = road_now(run, i);
    let road_x: Vec<f64> = x.iter().map(|x| x + places[0]).collect();
    let road_y: Vec<f64> = z.iter().map(|z| gain * z).collect();
    let (xg, theta, xf, xr, under) = match i {
        Some(i) => {
            let y = run.record.row(i);
            (
                y[col("x_G")],
                y[col("theta")],
                y[col("x_f")],
                y[col("x_r")],
                (y[col("z_f")], y[col("z_r")]),
            )
        }
        None => (0.0, 0.0, 0.0, 0.0, run.under()),
    };
    let wheels_x = if run.half.is_some() { vec![xf, xr] } else { vec![xf] };
    let unders = [under.0, under.1];
    let rest = TYRE_H + WHEEL_H + SUSP_H;
    let (mut tx, mut ty, mut sx, mut sy, mut dx, mut dy) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut wheels = vec![];
    let mut tops = vec![];
    for (j, place) in places.iter().enumerate() {
        let ground = gain * unders[j];
        let bottom = TYRE_H + gain * wheels_x[j];
        let top = rest + gain * (xg + theta * place);
        let (a, b) = zigzag(*place, ground, bottom, 4, 0.1);
        tx.extend(a);
        tx.push(f64::NAN);
        ty.extend(b);
        ty.push(f64::NAN);
        let (a, b) = zigzag(place - LEG, bottom + WHEEL_H, top, 5, 0.08);
        sx.extend(a);
        sx.push(f64::NAN);
        sy.extend(b);
        sy.push(f64::NAN);
        let (a, b) = dashpot(place + LEG, bottom + WHEEL_H, top, SUSP_H);
        dx.extend(a);
        dx.push(f64::NAN);
        dy.extend(b);
        dy.push(f64::NAN);
        wheels.push([place - WHEEL_HALF, bottom, place + WHEEL_HALF, bottom + WHEEL_H]);
        tops.push(top);
    }
    let front = places.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b)) + OVERHANG;
    let back = places.iter().fold(f64::INFINITY, |a, b| a.min(*b)) - OVERHANG;
    let underside = |px: f64| rest + gain * (xg + theta * px);
    let body = Curve::new(
        vec![back, front, front, back, back],
        vec![
            underside(back),
            underside(front),
            underside(front) + BODY_H,
            underside(back) + BODY_H,
            underside(back),
        ],
    );
    let middle = 0.5 * (wheels[0][3] + tops[0]);
    let spots = vec![
        ("sprung".to_string(), front, underside(front) + BODY_H),
        ("spring".to_string(), places[0] - LEG, middle),
        ("damper".to_string(), places[0] + LEG, middle),
        ("unsprung".to_string(), places[0] + WHEEL_HALF, wheels[0][1]),
    ];
    let (mass, k, c, wheel) = match run.half {
        Some(h) => (h.mass, h.spring_f, h.damper_f, h.wheel),
        None => (run.car.sprung, run.car.spring, run.car.damper, run.car.unsprung),
    };
    let values = vec![
        ("sprung".to_string(), format!("m = {} kg", sig(mass))),
        ("spring".to_string(), format!("k = {}", fmt(k, "N/m"))),
        ("damper".to_string(), format!("c = {}", fmt(c, "N·s/m"))),
        ("unsprung".to_string(), format!("mᵤ = {} kg", sig(wheel))),
    ];
    let span = (back - 1.0, front + 1.0);
    let (kx, ky): (Vec<f64>, Vec<f64>) = road_x
        .iter()
        .zip(&road_y)
        .filter(|(x, _)| **x >= span.0 && **x <= span.1)
        .map(|(x, y)| (*x, *y))
        .unzip();
    CarPicture {
        road: Curve::new(kx, ky),
        tyres: Curve::new(tx, ty),
        springs: Curve::new(sx, sy),
        dampers: Curve::new(dx, dy),
        wheels,
        body,
        rest: Curve::new(vec![front + 0.1, front + 0.9], vec![rest, rest]),
        spots,
        values,
        x_range: span,
    }
}

// ------------------------------------------------------------------ the body's free body

/// The forces on the body now, from rest: the suspension's spring −k s and damper −c ṡ, s its stretch; the half
/// car's at each axle, on the body drawn cut free.
pub fn free_body(run: &LiveCar, scale: Option<&mut ArrowScale>) -> FreeBody {
    let n = run.n();
    let (q, v) = (&run.z[..n], &run.z[n..]);
    let fit = |scale: Option<&mut ArrowScale>, largest: f64| match scale {
        Some(s) => s.update(run.t, largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };
    let Some(h) = run.half else {
        let c = run.car;
        let (s, ds) = (q[0] - q[1], v[0] - v[1]);
        let arrows = vec![
            arrow("spring", "kₛs", -c.spring * s, "energy.potential", None),
            arrow("damper", "cₛṡ", -c.damper * ds, "energy.dissipated", None),
        ];
        let total = fsum(arrows.iter().map(|a| a.value));
        let net = arrow("net", "mₛẍ", total, "strong", None);
        let largest = arrows.iter().chain([&net]).fold(0.0f64, |m, a| m.max(a.value.abs()));
        let scale = fit(scale, largest);
        return FreeBody {
            arrows,
            net,
            scale,
            ..FreeBody::default()
        };
    };
    let e = h.pieces();
    let dot = |row: &[f64; 4], x: &[f64]| row.iter().zip(x).map(|(a, b)| a * b).sum::<f64>();
    let stretch = [dot(&e[0], q), dot(&e[1], q)];
    let rate = [dot(&e[0], v), dot(&e[1], v)];
    let l = h.wheelbase();
    let g_at = -0.6 + 1.2 * h.rear / l; // G on the body as drawn, rear axle at −0.6, front at +0.6
    let forces = [
        (
            "front spring",
            "kₛs front",
            -h.spring_f * stretch[0],
            0.55,
            "energy.potential",
        ),
        (
            "front damper",
            "cₛṡ front",
            -h.damper_f * rate[0],
            0.65,
            "energy.dissipated",
        ),
        (
            "rear spring",
            "kₛs rear",
            -h.spring_r * stretch[1],
            -0.65,
            "energy.potential",
        ),
        (
            "rear damper",
            "cₛṡ rear",
            -h.damper_r * rate[1],
            -0.55,
            "energy.dissipated",
        ),
    ];
    let arrows: Vec<Arrow> = forces
        .iter()
        .map(|(name, sym, value, x, role)| force(name, sym, (0.0, *value), (*x, 0.0), role))
        .collect();
    let total = fsum(forces.iter().map(|f| f.2));
    let net = force("net", "mẍ", (0.0, total), (g_at, 0.0), "strong");
    let largest = forces
        .iter()
        .map(|f| f.2.abs())
        .chain([total.abs()])
        .fold(0.0f64, f64::max);
    let scale = fit(scale, largest);
    FreeBody {
        arrows,
        net,
        scale,
        outline: Some(Outline {
            boxes: vec![[-0.75, -0.12, 0.75, 0.12]],
            pins: vec![(g_at, 0.0)],
            role: "mass.0".into(),
            ..Outline::default()
        }),
        ..FreeBody::default()
    }
}

// ------------------------------------------------------------------ the trace

#[derive(Clone, Debug, PartialEq)]
pub struct TraceView {
    pub road: Curve,  // mm, the road under the front wheel
    pub wheel: Curve, // mm, the front wheel
    pub body: Curve,  // mm, the body (at G)
    pub rear: Curve,  // mm, the rear wheel (the half car's; else empty)
    pub span: (f64, f64),
    pub top: f64,        // mm, the largest
    pub marks: Vec<f64>, // the changes in the span (s)
}

pub fn trace(run: &LiveCar) -> TraceView {
    let r = &run.record;
    let i0 = r.window_start(TRACE_SPAN);
    let end = run.t;
    let span = ((end - TRACE_SPAN).max(0.0), end.max(TRACE_SPAN));
    if r.is_empty() {
        return TraceView {
            road: Curve::empty(),
            wheel: Curve::empty(),
            body: Curve::empty(),
            rear: Curve::empty(),
            span,
            top: 0.0,
            marks: vec![],
        };
    }
    let t = r.t[i0..].to_vec();
    let curve = |name: &str| Curve::new(t.clone(), r.column(col(name), i0).iter().map(|v| 1e3 * v).collect());
    let road = curve("z_f");
    let wheel = curve("x_f");
    let body = curve("x_G");
    let rear = if run.half.is_some() {
        curve("x_r")
    } else {
        Curve::empty()
    };
    let top = [&road, &wheel, &body, &rear]
        .iter()
        .flat_map(|c| c.y.iter())
        .fold(0.0f64, |a, b| a.max(b.abs()));
    let marks = run
        .edits
        .iter()
        .copied()
        .filter(|e| span.0 <= *e && *e <= span.1)
        .collect();
    TraceView {
        road,
        wheel,
        body,
        rear,
        span,
        top,
        marks,
    }
}

/// What's been counted since the last change.
pub fn readout(run: &LiveCar) -> String {
    let seconds = run.counted();
    if seconds < 1.0 {
        return "Counting from the last change: the RMS values come in as it drives.".into();
    }
    let rms = run.rms();
    let weight = run.weights().0;
    let lift = run.lift();
    let off = if lift > 0.0 {
        format!(
            " The tire would leave the road {} % of the time.",
            number(100.0 * lift, 2)
        )
    } else {
        String::new()
    };
    format!(
        "Over the last {} s: the body {} RMS, the suspension {} of travel RMS, the tire's load ±{} % of its static \
         {}.{off}",
        sig(seconds),
        fmt(rms[BODY], "m/s²"),
        fmt(rms[TRAVEL], "m"),
        sig(100.0 * rms[TYRE] / weight),
        fmt(weight, "N")
    )
}

// ------------------------------------------------------------------ the PSDs tab

#[derive(Clone, Debug, PartialEq)]
pub struct PsdView {
    pub built: Curve,  // the drive's estimate
    pub theory: Curve, // the exact PSD (empty unless asked for)
    pub modes: Vec<f64>,
    pub title: String,
    pub unit: String, // its PSD's
    pub note: String,
}

/// One output's PSD built by driving (Welch, since the last change) and, asked for, the exact one.
pub fn psd_view(run: &LiveCar, channel: usize, theory: bool) -> Result<PsdView> {
    let unit = format!("({})²/Hz", UNITS[channel]);
    let title = CHANNELS[channel].to_string();
    let modes = modes(run)?;
    let exact = if theory {
        let f = geomspace(PSD_BAND.0, PSD_BAND.1, 600);
        let p = run.prediction(&f)?;
        Curve::new(f, p[channel].clone())
    } else {
        Curve::empty()
    };
    let Some(spectra) = run.spectra() else {
        let note = format!(
            "Building: the first estimate lands after {} s of driving since the last change, then each half block \
             averages in.",
            number(run.block_seconds(), 2)
        );
        return Ok(PsdView {
            built: Curve::empty(),
            theory: exact,
            modes,
            title,
            unit,
            note,
        });
    };
    let (bx, by): (Vec<f64>, Vec<f64>) = spectra
        .f
        .iter()
        .zip(&spectra.psd)
        .filter(|(f, _)| **f >= PSD_BAND.0 && **f <= PSD_BAND.1)
        .map(|(f, p)| (*f, p[channel]))
        .unzip();
    let rms = run.rms()[channel];
    let mut note = format!(
        "{} blocks averaged, {} s of driving: RMS {}, the square root of the area under it.",
        spectra.blocks,
        sig(run.counted()),
        fmt(rms, UNITS[channel])
    );
    if theory {
        let area = trapezoid(&exact.y, &exact.x).sqrt();
        note += &format!(" The exact PSD's area: {}.", fmt(area, UNITS[channel]));
        if channel == TYRE && run.half.is_none() {
            let road = Road {
                grade: run.grade.clone(),
                speed: run.speed,
            };
            let lift = response(&run.car, &road)?.lift_probability();
            note += &format!(
                " Gaussian, the tire would leave the road {} % of the time.",
                number(100.0 * lift, 3)
            );
        }
    }
    Ok(PsdView {
        built: Curve::new(bx, by),
        theory: exact,
        modes,
        title,
        unit,
        note,
    })
}

// ------------------------------------------------------------------ the Trade-off tab

#[derive(Clone, Debug, PartialEq)]
pub struct TradeView {
    pub curves: Vec<Curve>, // a curve a spring: the body's RMS acceleration (m/s²) against the tire's load (%)
    pub labels: Vec<String>,
    pub now: Curve,   // this car (worked out)
    pub drive: Curve, // where the drive's RMS values have got to (empty until `COUNTED` s)
    pub note: String,
}

/// The Trade-off's curves: the body's RMS acceleration and the tire's load (%), a row a spring, a column a damper.
pub type Swept = (Vec<Vec<f64>>, Vec<Vec<f64>>);

/// The tradeoff over `SPRING_FACTORS` and the dampers: (body, tire %) a spring (`_sweep`).
pub fn sweep(c: &Car, r: &Road) -> Result<Swept> {
    let springs: Vec<f64> = SPRING_FACTORS.iter().map(|f| f * c.spring).collect();
    let t = tradeoff(c, r, &springs, &dampers())?;
    let tyre = t
        .tyre
        .iter()
        .map(|row| row.iter().map(|v| 100.0 * v).collect())
        .collect();
    Ok((t.body, tyre))
}

fn argmin(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x < v[best] {
            best = i;
        }
    }
    best
}

/// The Trade-off tab: the quarter car's (the half car's front corner's); `swept`, `sweep(car(s), road(s))`, which the
/// page keeps.
pub fn trade_view(s: &CarState, run: &LiveCar, swept: &Swept) -> Result<TradeView> {
    let (c, r) = (car(s), road(s));
    let (body, tyre) = swept;
    let curves = (0..SPRING_FACTORS.len())
        .map(|i| Curve::new(tyre[i].clone(), body[i].clone()))
        .collect();
    let labels = SPRING_FACTORS
        .iter()
        .map(|f| format!("{} kN/m", sig(f * s.spring)))
        .collect();
    let i = SPRING_FACTORS.iter().position(|f| *f == 1.0).expect("the car's spring");
    let d = dampers();
    let comfort = d[argmin(&body[i])];
    let grip = d[argmin(&tyre[i])];
    let now = response(&c, &r)?;
    let drive = if run.counted() >= COUNTED && run.half.is_none() {
        let rms = run.rms();
        Curve::point(100.0 * rms[TYRE] / run.weights().0, rms[BODY])
    } else {
        Curve::empty()
    };
    let mut note = format!(
        "On this spring, comfort is best at {} N·s/m and grip at {}: no damper is best for both. This car: {} and ±{} %.",
        sig(comfort),
        sig(grip),
        fmt(now.rms[0], "m/s²"),
        sig(100.0 * now.load_ratio())
    );
    if run.half.is_some() {
        note += " (The quarter car's: the half car's front corner.)";
    } else if !drive.is_empty() {
        note += " The ring is the drive's so far.";
    }
    Ok(TradeView {
        curves,
        labels,
        now: Curve::point(100.0 * now.load_ratio(), now.rms[0]),
        drive,
        note,
    })
}

// ------------------------------------------------------------------ the Half car tab

#[derive(Clone, Debug, PartialEq)]
pub struct HalfView {
    pub bounce: Curve,   // the share of the road reaching the body's bounce, |cos(π f L/v)|, against f (Hz)
    pub pitch: Curve,    // and its pitch, |sin(π f L/v)|
    pub modes: Vec<f64>, // Hz, the body's two
    pub ends: (f64, f64), // Hz, each end on its own spring
    pub note: String,
}

pub fn half_view(s: &CarState, run: &LiveCar) -> Result<HalfView> {
    let h = half_car(s);
    let v = s.kmh / 3.6;
    let l = h.wheelbase();
    let f = linspace(0.05, 10.0, 800);
    let pi = std::f64::consts::PI;
    let bounce = Curve::new(f.clone(), f.iter().map(|f| (pi * f * l / v).cos().abs()).collect());
    let pitch = Curve::new(f.clone(), f.iter().map(|f| (pi * f * l / v).sin().abs()).collect());
    let body: Vec<f64> = h.modes()?[..2].to_vec();
    let ends = h.ends();
    let mut note = format!(
        "The rear wheel meets the road {} s after the front ({} m at {} km/h): at {} Hz the two are opposite and the \
         body only pitches; at {} Hz they're together and it only bounces. The body's modes: {} and {} Hz; each end on \
         its own spring, {} Hz front and {} Hz rear.",
        number(l / v, 2),
        sig(l),
        sig(s.kmh),
        number(v / (2.0 * l), 3),
        number(v / l, 3),
        sig(body[0]),
        sig(body[1]),
        sig(ends.0),
        sig(ends.1)
    );
    if (s.index - 1.0).abs() < 1e-9 {
        note += " At a dynamic index of 1 those are the same: each end bounces on its own.";
    }
    if run.half.is_some() && run.counted() >= 1.0 {
        let from = run.record.t.partition_point(|t| *t <= run.changed_at);
        let pitch_col = run.record.column(col("pitch"), from);
        let mean = pitch_col.iter().map(|p| p * p).sum::<f64>() / pitch_col.len() as f64;
        note += &format!(
            " Driving: the body pitches {} RMS.",
            fmt(mean.sqrt().to_degrees(), "°/s²")
        );
    } else if run.half.is_none() {
        note += " Switch on Half car to drive it.";
    }
    Ok(HalfView {
        bounce,
        pitch,
        modes: body,
        ends,
        note,
    })
}
