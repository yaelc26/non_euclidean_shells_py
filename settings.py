from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple

@dataclass
class Settings:
    vertices_file: str
    faces_file: str
    loops: int
    save_every: int

    abar: Tuple[str, str, str, str]
    bbar: Tuple[str, str, str, str]

    thickness: str
    E: str
    nu: str

    # embedding expressions X0(u,v), Y0(u,v), Z0(u,v)
    embed: Tuple[str, str, str]

    eta: str
    lambdaG: str
    muG: str

    gamma: Tuple[str, str, str, str, str, str, str, str]

    thickness_adjust: float
    metric_adjust: float
    connection_adjust: float

    include_bending: bool = True
    include_connection: bool = True
    periodic_v: bool = False
    v_period: float = 2.0 * 3.141592653589793
    restart: int = 0
