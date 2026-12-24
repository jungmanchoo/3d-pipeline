"""Body mass from mesh volume (docs/specs/body-fit.md "Weight input (D-20)"): Anny has no mass of its own."""
import trimesh

BODY_DENSITY_KG_PER_L = 1.01  # adult whole-body density is about 1.01-1.06 kg/L (references.md) [I]


def body_mass_kg(mesh: trimesh.Trimesh) -> float:
    """Volume (cm^3) of a closed body mesh times BODY_DENSITY_KG_PER_L."""
    if not mesh.is_watertight:
        raise ValueError("body mesh is not closed: its volume, and so its mass, is undefined")
    return float(mesh.volume) / 1000 * BODY_DENSITY_KG_PER_L
