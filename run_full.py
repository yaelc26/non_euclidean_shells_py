import argparse, os, numpy as np
from shell_fem.io import read_run_input, read_vertices, read_faces
from shell_fem.geometry import face_uv_centers
from shell_fem.expressions import eval_exprs
from shell_fem.solver_jax import solve_lbfgs_jax

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_input")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    s = read_run_input(args.run_input)
    uv, flags = read_vertices(s.vertices_file)
    tri, opp, neigh = read_faces(s.faces_file)

    centers = face_uv_centers(uv, tri, s.periodic_v, s.v_period)
    u0, v0 = centers[:,0], centers[:,1]

    preferred = {
        "abar": eval_exprs(list(s.abar), u0, v0),
        "bbar": eval_exprs(list(s.bbar), u0, v0),
        "gamma": eval_exprs(list(s.gamma), u0, v0),
    }

    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "preferred_fields.npz"),
             uv=uv, flags=flags, tri=tri, neigh=neigh, face_uv=centers,
             abar=preferred["abar"], bbar=preferred["bbar"], gamma=preferred["gamma"])

    # boundary conditions: flags != 0 means fixed (matching your earlier convention)
    fixed_flags = (flags != 0)

    print("fixed_flags unique:", np.unique(fixed_flags, return_counts=True), flush=True)
    fixed_flags = np.zeros_like(fixed_flags, dtype=bool)  # make ALL vertices free
    print("fixed_flags unique (after override):", np.unique(fixed_flags, return_counts=True), flush=True)

    res = solve_lbfgs_jax(uv, tri, neigh, s, preferred, fixed_flags, args.out)
    print(res.message)
    print("Wrote X_final.npy and result.txt in", args.out)

if __name__ == "__main__":
    main()
