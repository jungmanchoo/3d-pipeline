"""Info-page fabric -> simulation material (docs/specs/product-reader.md "Fabric -> material"). The values are ours [I]."""
from __future__ import annotations

from ..schema import Fabric

DENSITY = {"thin": 0.15, "medium": 0.2, "thick": 0.3}  # kg/m2
BEND_COMPLIANCE = {"thin": 4e-4, "medium": 1e-4, "thick": 2.5e-5}
TRI_KE_KA = {"none": (15.0, 30.0), "slight": (10.0, 20.0), "medium": (7.0, 14.0), "high": (4.0, 8.0)}
STRETCH_COMPLIANCE = {"none": 0.0, "slight": 2e-6, "medium": 1e-5, "high": 4e-5}
SYNTHETIC = ("polyester", "nylon")


def _rows(fabric: Fabric) -> tuple[str, str]:
    """(thickness, stretch); an unknown one is NeDO's own anchor."""
    return fabric.thickness or "medium", fabric.stretch or "slight"


def nedo_material(fabric: Fabric) -> dict[str, float]:
    thickness, stretch = _rows(fabric)
    synthetic = sum(f.percent for f in fabric.composition if f.fibre.lower() in SYNTHETIC) / 100
    tri_ke, tri_ka = TRI_KE_KA[stretch]
    return {"tri_ke": tri_ke, "tri_ka": tri_ka, "density": DENSITY[thickness],
            "friction": round(0.6 - 0.2 * min(synthetic, 1.0), 4)}


def xpbd_compliance(fabric: Fabric) -> dict[str, float]:
    thickness, stretch = _rows(fabric)
    return {"stretch": STRETCH_COMPLIANCE[stretch], "bend": BEND_COMPLIANCE[thickness]}
