use charney::swe::{StepError, StepStage, Work};
use charney::{Mesh, Model, Sphere, State, Surface, Wgs84};

fn equal_bits(a: &State, b: &State) {
    assert_eq!(
        a.h.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        b.h.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        a.u.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        b.u.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(a.tracer_mass.len(), b.tracer_mass.len());
    for (a, b) in a.tracer_mass.iter().zip(&b.tracer_mass) {
        assert_eq!(
            a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
}

fn fixture<S: Surface>(surface: &S) -> (Model, State, Work) {
    let mesh = Mesh::icosahedral(1, surface);
    let mut s = State::with_tracers(&mesh, 2);
    for (i, h) in s.h.iter_mut().enumerate() {
        *h = 1.0 + 0.02 * (i as f64).sin();
    }
    for (i, u) in s.u.iter_mut().enumerate() {
        *u = 0.03 * ((i as f64) * 0.9).cos();
    }
    for (i, &h) in s.h.iter().enumerate() {
        s.tracer_mass[0][i] = 0.25 * h;
        s.tracer_mass[1][i] = -0.3 * h;
    }
    let work = Work::for_state(&mesh, &s);
    (Model::new(mesh, surface, 1.0, 0.01), s, work)
}

#[test]
fn checked_matches_legacy_bitwise_for_admitted_states() {
    for flat in [false, true] {
        let sphere = Sphere::new(1.0);
        let spheroid = Wgs84::WGS84;
        let (mut m, mut a, mut w) = if flat {
            fixture(&spheroid)
        } else {
            fixture(&sphere)
        };
        let mut b = a.clone();
        let mut wb = Work::for_state(&m.mesh, &b);
        for _ in 0..10 {
            let dt = 0.005;
            m.try_step(&mut a, dt, &mut w).unwrap();
            m.step(&mut b, dt, &mut wb);
            equal_bits(&a, &b);
        }
    }
}

#[test]
fn rejected_initial_state_and_step_leave_all_fields_unchanged() {
    let (mut m, mut s, mut w) = fixture(&Sphere::new(1.0));
    let old = s.clone();
    assert_eq!(
        m.try_step(&mut s, 0.0, &mut w),
        Err(StepError::InvalidTimeStep)
    );
    equal_bits(&s, &old);
    assert_eq!(
        m.try_step(&mut s, f64::NAN, &mut w),
        Err(StepError::InvalidTimeStep)
    );
    equal_bits(&s, &old);
    s.h[0] = 0.0;
    let old = s.clone();
    assert_eq!(
        m.try_step(&mut s, 0.005, &mut w),
        Err(StepError::NonPositiveThickness {
            stage: StepStage::Initial,
            cell: 0
        })
    );
    equal_bits(&s, &old);
    s.h[0] = 1.0;
    s.tracer_mass[1][0] = f64::NAN;
    let old = s.clone();
    assert_eq!(
        m.try_step(&mut s, 0.005, &mut w),
        Err(StepError::NonFinite {
            stage: StepStage::Initial
        })
    );
    equal_bits(&s, &old);
}

#[test]
fn shape_and_parameter_errors_are_observable() {
    let (mut m, mut s, mut w) = fixture(&Sphere::new(1.0));
    let old = s.clone();
    m.g = f64::INFINITY;
    assert_eq!(
        m.try_step(&mut s, 0.005, &mut w),
        Err(StepError::InvalidModelParameters)
    );
    equal_bits(&s, &old);
    m.g = 1.0;
    let mut other = Work::for_state(&m.mesh, &State::zeros(&m.mesh));
    assert_eq!(
        m.try_step(&mut s, 0.005, &mut other),
        Err(StepError::WorkShape)
    );
    equal_bits(&s, &old);
    s.tracer_mass[1].pop();
    let old = s.clone();
    assert_eq!(
        m.try_step(&mut s, 0.005, &mut w),
        Err(StepError::StateShape)
    );
    equal_bits(&s, &old);
}

#[test]
fn drying_stage_rolls_back_and_workspace_can_retry() {
    let (mut m, mut s, mut w) = fixture(&Sphere::new(1.0));
    let old = s.clone();
    let result = m.try_step(&mut s, 1.0e6, &mut w);
    assert!(matches!(
        result,
        Err(StepError::NonPositiveThickness {
            stage: StepStage::Second,
            ..
        })
    ));
    equal_bits(&s, &old);
    assert_eq!(
        m.try_integrate(&mut s, 1.0e6, 3, &mut w)
            .unwrap_err()
            .completed_steps,
        0
    );
    equal_bits(&s, &old);
    let mut b = old.clone();
    let mut wb = Work::for_state(&m.mesh, &b);
    m.try_step(&mut s, 0.005, &mut w).unwrap();
    m.step(&mut b, 0.005, &mut wb);
    equal_bits(&s, &b);
}

#[test]
fn lake_at_rest_is_exact_for_dyadic_topography() {
    for on_earth in [false, true] {
        let (mut m, mut s, mut w) = if on_earth {
            fixture(&Wgs84::WGS84)
        } else {
            fixture(&Sphere::new(1.0))
        };
        s.u.fill(0.0);
        for (i, h) in s.h.iter_mut().enumerate() {
            m.bottom[i] = (i % 7) as f64 / 16.0;
            *h = 1.0 - m.bottom[i];
            s.tracer_mass[0][i] = 0.25 * *h;
            s.tracer_mass[1][i] = -0.5 * *h;
        }
        let old = s.clone();
        m.try_integrate(&mut s, 0.05, 8, &mut w).unwrap();
        equal_bits(&s, &old);
    }
}

#[test]
fn all_detected_rejections_preserve_prognostic_fields() {
    let (mut m, old, mut w) = fixture(&Sphere::new(1.0));
    let mut stages = [false; 3];
    for i in 1..=160 {
        let dt = i as f64 * 0.125;
        let mut s = old.clone();
        if let Err(e) = m.try_step(&mut s, dt, &mut w) {
            match e {
                StepError::NonPositiveThickness {
                    stage: StepStage::Second,
                    ..
                } => stages[0] = true,
                StepError::NonPositiveThickness {
                    stage: StepStage::Third,
                    ..
                } => stages[1] = true,
                StepError::NonPositiveThickness {
                    stage: StepStage::Fourth,
                    ..
                } => stages[2] = true,
                _ => {}
            }
            equal_bits(&s, &old);
        }
    }
    assert!(stages.into_iter().all(|s| s));
}

#[test]
fn finite_initial_fields_can_still_overflow_a_stage() {
    let (mut m, mut s, mut work) = fixture(&Sphere::new(1.0));
    s.u.fill(f64::MAX);
    let old = s.clone();
    assert_eq!(
        m.try_step(&mut s, 0.01, &mut work),
        Err(StepError::NonFinite {
            stage: StepStage::Second
        })
    );
    equal_bits(&s, &old);
}
