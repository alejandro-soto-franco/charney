//! Emit every prognostic binary64 word after a checked level-6 simulation.
//! Level 6 crosses the actual 65,536-element parallel dispatch threshold.
use charney::swe::Work;
use charney::{Mesh, Model, Sphere, State};
use std::io::{self, Write};

fn main() -> io::Result<()> {
    let surface = Sphere::new(1.0);
    let mesh = Mesh::icosahedral(6, &surface);
    let mut s = State::with_tracers(&mesh, 2);
    for (i, h) in s.h.iter_mut().enumerate() {
        *h = 1.0 + 0.01 * ((i % 31) as f64 - 15.0) / 16.0;
    }
    for (i, u) in s.u.iter_mut().enumerate() {
        *u = 0.03 * ((i % 37) as f64 - 18.0) / 19.0;
    }
    for i in 0..s.h.len() {
        s.tracer_mass[0][i] = s.h[i] * 0.5;
        s.tracer_mass[1][i] = s.h[i] * ((i % 13) as f64 - 6.0) / 16.0;
    }
    let mut m = Model::new(mesh, &surface, 1.0, 0.01);
    let mut work = Work::for_state(&m.mesh, &s);
    assert!(s.u.len() > 65536);
    m.try_integrate(&mut s, 0.0001, 3, &mut work)
        .expect("admitted steps");
    eprintln!(
        "threads={} cells={} edges={} duals={} words={}",
        charney::parallel::threads(),
        m.mesh.n_cells(),
        m.mesh.n_edges(),
        m.mesh.n_duals(),
        s.h.len() + s.u.len() + s.tracer_mass.iter().map(Vec::len).sum::<usize>()
    );
    let mut out = io::BufWriter::new(io::stdout().lock());
    for v in s.h.iter().chain(&s.u).chain(s.tracer_mass.iter().flatten()) {
        out.write_all(&v.to_bits().to_le_bytes())?;
    }
    out.flush()
}
