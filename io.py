import numpy as np
from .settings import Settings

def _strip_comments(s: str) -> str:
    s = s.split('%', 1)[0]
    s = s.split('#', 1)[0]
    return s.strip()

def read_vertices(path):
    with open(path) as f:
        n = int(_strip_comments(f.readline()))
        uv = np.zeros((n,2), dtype=float)
        flags = np.zeros(n, dtype=int)
        for _ in range(n):
            parts = _strip_comments(f.readline()).split()
            if not parts:
                continue
            i,u,v,fl = parts
            i = int(i)
            uv[i] = [float(u), float(v)]
            flags[i] = int(float(fl))
    return uv, flags

def read_faces(path):
    with open(path) as f:
        F = int(_strip_comments(f.readline()))
        tri = np.zeros((F,3), dtype=int)
        opp = np.zeros((F,3), dtype=int)
        neigh = np.zeros((F,3), dtype=int)
        for _ in range(F):
            parts = _strip_comments(f.readline()).split()
            if not parts:
                continue
            t = int(parts[0])
            tri[t] = list(map(int, parts[1:4]))
            opp[t] = list(map(int, parts[4:7]))
            neigh[t] = list(map(int, parts[7:10]))
    return tri, opp, neigh

def read_run_input(path):
    with open(path) as f:
        raw = []
        for l in f:
            s = _strip_comments(l)
            if s != "":
                raw.append(s)
    lines = raw
    i = 0
    vertices_file = lines[i]; i+=1
    faces_file = lines[i]; i+=1
    loops = int(float(lines[i])); i+=1
    save_every = int(float(lines[i])); i+=1

    abar = tuple(lines[i:i+4]); i+=4
    bbar = tuple(lines[i:i+4]); i+=4

    thickness = lines[i]; i+=1
    E = lines[i]; i+=1
    nu = lines[i]; i+=1

    embed = (lines[i], lines[i+1], lines[i+2]); i+=3

    eta = lines[i]; i+=1
    lambdaG = lines[i]; i+=1
    muG = lines[i]; i+=1

    gamma = tuple(lines[i:i+8]); i+=8

    thickness_adjust = float(lines[i]); i+=1
    metric_adjust = float(lines[i]); i+=1
    connection_adjust = float(lines[i]); i+=1

    # optional extended flags
    include_bending = True
    include_connection = True
    periodic_v = False
    v_period = 2*np.pi
    restart = 0
    rest = lines[i:]
    if len(rest) == 1:
        restart = int(float(rest[0]))
    elif len(rest) >= 5:
        include_bending = bool(int(float(rest[0])))
        include_connection = bool(int(float(rest[1])))
        periodic_v = bool(int(float(rest[2])))
        v_period = float(rest[3])
        restart = int(float(rest[4]))
    return Settings(vertices_file, faces_file, loops, save_every,
                    abar, bbar, thickness, E, nu, embed,
                    eta, lambdaG, muG, gamma,
                    thickness_adjust, metric_adjust, connection_adjust,
                    include_bending, include_connection, periodic_v, v_period, restart)
