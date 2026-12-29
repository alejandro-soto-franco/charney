//! Emit the actual incidence rows, metric factors and operator evaluations.
use charney::{Mesh, Sphere, Surface, Wgs84, dec};

fn emit<S: Surface>(name: &str, level: u32, surface: &S) {
    let mesh = Mesh::icosahedral(level, surface);
    let potential: Vec<f64> = (0..mesh.n_cells())
        .map(|i| ((17 * i + 11 * level as usize) % 97) as f64)
        .collect();
    let flux: Vec<f64> = (0..mesh.n_edges())
        .map(|i| ((13 * i + 7 * level as usize) % 31) as f64 - 15.0)
        .collect();
    let mut grad = vec![0.; mesh.n_edges()];
    let mut div = vec![0.; mesh.n_cells()];
    let mut curl = vec![0.; mesh.n_duals()];
    dec::gradient(&mesh, &potential, &mut grad);
    dec::divergence(&mesh, &flux, &mut div);
    dec::curl(&mesh, &grad, &mut curl);
    println!(
        "M,{name},{level},{},{},{}",
        mesh.n_cells(),
        mesh.n_edges(),
        mesh.n_duals()
    );
    for e in 0..mesh.n_edges() {
        let [a, b] = mesh.cells_on_edge[e];
        println!(
            "E,{e},{a},{b},{:.17e},{:.17e},{:.17e},{:.17e}",
            mesh.dc[e], mesh.dv[e], flux[e], grad[e]
        );
    }
    for c in 0..mesh.n_cells() {
        print!(
            "C,{c},{:.17e},{:.17e},{:.17e}",
            mesh.area_cell[c], potential[c], div[c]
        );
        for (&e, &dv) in mesh
            .edges_on_cell
            .row(c)
            .iter()
            .zip(mesh.signed_dv_on_cell.row(c))
        {
            print!(",{e}:{dv:.17e}");
        }
        println!();
    }
    for (d, &vorticity) in curl.iter().enumerate() {
        print!("D,{d},{:.17e},{:.17e}", mesh.area_dual[d], vorticity);
        for (&e, &dc) in mesh.edges_on_dual[d].iter().zip(&mesh.signed_dc_on_dual[d]) {
            print!(",{e}:{dc:.17e}");
        }
        println!();
    }
}
fn main() {
    for level in 0..=3 {
        emit("sphere", level, &Sphere::EARTH);
        emit("wgs84", level, &Wgs84::WGS84);
    }
}
