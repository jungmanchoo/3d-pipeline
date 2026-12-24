"""이전 팀원의 t-man-fit(a2e3532)에서 그대로 가져온 부분. push_out: 몸을 뚫은 천을 밖으로 민다. self_crossings: 천끼리 겹친 곳을 센다. 단위 cm, CPU에서 돈다."""
import numpy as np
import warp as wp

BODY_GAP_CM = 0.2  # NeDO's body_contact_radius
MAX_PUSH_CM = 1.0  # deeper than this is a failed drape, left for the penetration check
PUSH_PASSES = 3  # one push can land inside another body part


@wp.func
def _push_point(mesh: wp.uint64, p: wp.vec3, accuracy: float):
    """(p moved outside if it is inside by at most MAX_PUSH_CM, depth of p inside the mesh); shared with the live gate.

    accuracy: of the winding number; warp's default 2.0 offline.
    """
    q = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0e6, accuracy)
    if q.sign >= 0.0:
        return p, 0.0
    closest = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    depth = wp.length(closest - p)
    if depth > MAX_PUSH_CM:
        return p, depth
    normal = (closest - p) / depth if depth > 1.0e-4 else wp.mesh_eval_face_normal(mesh, q.face)
    return closest + normal * BODY_GAP_CM, depth


@wp.kernel
def _push_out(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    moved, _ = _push_point(mesh, points[i], 2.0)
    out[i] = moved


@wp.kernel
def _depth(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    _, depth = _push_point(mesh, points[i], 2.0)
    out[i] = depth


def body_mesh(body_v, body_f):
    wp.config.quiet = True
    wp.init()
    return wp.Mesh(points=wp.array(body_v, dtype=wp.vec3, device="cpu"),
                   indices=wp.array(np.asarray(body_f).ravel(), dtype=wp.int32, device="cpu"),
                   support_winding_number=True)


def depths(points, mesh):
    """Depth (cm) of each point inside the body mesh, 0 outside."""
    out = wp.zeros(len(points), dtype=wp.float32, device="cpu")
    wp.launch(_depth, dim=len(points), inputs=[mesh.id, wp.array(points, dtype=wp.vec3, device="cpu")],
              outputs=[out], device="cpu")
    return out.numpy().copy()


def push_out(points, body_v, body_f, mesh=None):
    """Points (cm) inside the body move BODY_GAP_CM outside its surface; all others are returned unchanged."""
    mesh = mesh or body_mesh(body_v, body_f)
    before = np.asarray(points, dtype=np.float32)
    now = before
    for _ in range(PUSH_PASSES):
        out = wp.zeros(len(now), dtype=wp.vec3, device="cpu")
        wp.launch(_push_out, dim=len(now), inputs=[mesh.id, wp.array(now, dtype=wp.vec3, device="cpu")],
                  outputs=[out], device="cpu")
        moved, now = not np.array_equal(out.numpy(), now), out.numpy().copy()
        if not moved:
            break
    result = np.array(points, dtype=float)
    changed = (now != before).any(1)
    result[changed] = now[changed]
    return result


@wp.kernel
def _edge_crossings(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), triangles: wp.array(dtype=wp.int32),
                    edges: wp.array(dtype=wp.vec2i), count: wp.array(dtype=wp.int32)):
    e = wp.tid()
    a, b = edges[e][0], edges[e][1]
    p, q = points[a], points[b]
    found = wp.mesh_query_aabb(mesh, wp.min(p, q), wp.max(p, q))
    t = int(0)
    n = int(0)
    while wp.mesh_query_aabb_next(found, t):
        i, j, k = triangles[3 * t], triangles[3 * t + 1], triangles[3 * t + 2]
        if i == a or i == b or j == a or j == b or k == a or k == b:
            continue  # the edge's own or a neighbouring triangle
        v0, v1, v2 = points[i], points[j], points[k]
        normal = wp.cross(v1 - v0, v2 - v0)
        dp, dq = wp.dot(p - v0, normal), wp.dot(q - v0, normal)
        if dp * dq >= 0.0:
            continue
        s = p + (q - p) * (dp / (dp - dq))
        c0 = wp.dot(wp.cross(v1 - v0, s - v0), normal)
        c1 = wp.dot(wp.cross(v2 - v1, s - v1), normal)
        c2 = wp.dot(wp.cross(v0 - v2, s - v2), normal)
        if (c0 >= 0.0 and c1 >= 0.0 and c2 >= 0.0) or (c0 <= 0.0 and c1 <= 0.0 and c2 <= 0.0):
            n += 1
    count[e] = n


def self_crossings(vertices: np.ndarray, faces: np.ndarray) -> int:
    """Cloth self-intersection: (edge, triangle) pairs where a mesh edge passes through a triangle that shares no
    vertex with it. Use the welded mesh (vertices (V, 3), faces (F, 3)); seams of an unwelded one never cross."""
    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError(f"need (V, 3) vertices and (F, 3) faces, got {vertices.shape} and {faces.shape}")
    if not np.isfinite(vertices).all():
        raise ValueError("vertices are not finite")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("faces index outside the vertices")
    edges = np.unique(np.sort(np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1), axis=0)
    wp.config.quiet = True
    wp.init()
    points = wp.array(vertices, dtype=wp.vec3, device="cpu")
    triangles = wp.array(faces.astype(np.int32).ravel(), dtype=wp.int32, device="cpu")
    mesh = wp.Mesh(points=points, indices=triangles)
    count = wp.zeros(len(edges), dtype=wp.int32, device="cpu")
    wp.launch(_edge_crossings, dim=len(edges),
              inputs=[mesh.id, points, triangles, wp.array(edges.astype(np.int32), dtype=wp.vec2i, device="cpu")],
              outputs=[count], device="cpu")
    return int(count.numpy().sum())


def depths_cm(points, body_v, body_f):
    """점마다 몸 안으로 들어간 깊이(cm). 밖이면 0"""
    out = wp.zeros(len(points), dtype=wp.float32, device="cpu"); mesh = body_mesh(body_v, body_f)
    wp.launch(_depth, dim=len(points), inputs=[mesh.id, wp.array(points, dtype=wp.vec3, device="cpu")], outputs=[out], device="cpu")
    return out.numpy().copy()
