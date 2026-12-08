from typing import NamedTuple

import torch

from . import _alloc, _native, _stream


def _check_shape(name, tensor, shape):
    if tensor.ndim == len(shape) and all(want is None or got == want for got, want in zip(tensor.shape, shape)):
        return
    dims = ", ".join("*" if size is None else str(size) for size in shape)
    raise ValueError(f"{name} must have shape ({dims}), got {tuple(tensor.shape)}")


def _check_indices(name, index, size, lowest=0):
    if index.numel() and not torch.cuda.is_current_stream_capturing():
        lo, hi = torch.stack(torch.aminmax(index)).tolist()
        if lo < lowest or hi >= size:
            raise ValueError(f"{name} must lie in [{lowest}, {size}), got values in [{lo}, {hi}]")


class MeshBVH(NamedTuple):
    triangles: torch.Tensor
    index: torch.Tensor
    child: torch.Tensor
    box: torch.Tensor


def _spread_bits(x):
    for shift, keep in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF),
                        (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
        x = (x | (x << shift)) & keep
    return x


def mesh_bvh(triangles: torch.Tensor) -> MeshBVH:
    _check_shape("triangles", triangles, (None, 3, 3))
    n = len(triangles)
    if not n:
        raise ValueError("mesh_bvh needs at least one triangle")
    center = (triangles.amin(1) + triangles.amax(1)) * 0.5
    finite = center.isfinite()
    lo = center.masked_fill(~finite, float("inf")).amin(0)
    hi = center.masked_fill(~finite, -float("inf")).amax(0)
    top = 2**21 - 1
    grid = ((center - lo) / (hi - lo).clamp_min(1e-30) * top).long().clamp_(0, top)
    x, y, z = _spread_bits(grid).unbind(1)
    codes, order = ((x << 2) | (y << 1) | z).sort()
    triangles = triangles[order]
    internal = max(n - 1, 1)
    child = _alloc(triangles, (internal, 2), torch.int32)
    parent = _alloc(triangles, (2 * n - 1,), torch.int32)
    box = _alloc(triangles, (2 * n - 1, 6), torch.float32)
    visits = torch.zeros(internal, dtype=torch.int32, device=triangles.device)
    _native("mesh_bvh_build", codes, triangles, n, child, parent, visits, box, _stream(triangles))
    return MeshBVH(triangles, order.int(), child[:n - 1], box)


def _tree_args(bvh):
    return bvh.triangles, bvh.index, len(bvh.triangles), bvh.child, bvh.box


def closest_point_on_mesh(bvh: MeshBVH, points: torch.Tensor,
                          max_dist: float = float("inf")) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _check_shape("points", points, (None, 3))
    if bvh.triangles.device != points.device:
        raise ValueError(f"bvh is on {bvh.triangles.device} but points are on {points.device}")
    n = len(points)
    dist = _alloc(points, (n,), torch.float32)
    face = _alloc(points, (n,), torch.int64)
    points = points.contiguous()
    if max_dist < 0:
        return dist.fill_(float(max_dist)), points.clone(), face.fill_(-1)
    closest = _alloc(points, (n, 3), torch.float32)
    _native("closest_point_on_mesh", points, n, *_tree_args(bvh), float(max_dist),
            dist, closest, face, _stream(points))
    return dist, closest, face


def closest_hit_on_mesh(bvh: MeshBVH, origins: torch.Tensor, directions: torch.Tensor,
                        tmin: float = 0.0, tmax: float = float("inf"),
                        cull_backface: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    _check_shape("origins", origins, (None, 3))
    n = len(origins)
    _check_shape("directions", directions, (n, 3))
    if origins.device != bvh.triangles.device or origins.device != directions.device:
        raise ValueError(f"bvh is on {bvh.triangles.device}, origins on {origins.device} and directions on {directions.device}")
    hit = _alloc(origins, (n,), torch.float32)
    face = _alloc(origins, (n,), torch.int64)
    _native("closest_hit_on_mesh", origins.contiguous(), directions.contiguous(), n, *_tree_args(bvh),
            float(tmin), float(tmax), bool(cull_backface), hit, face, _stream(origins))
    return hit, face


def connected_components(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    if isinstance(num_nodes, bool) or not isinstance(num_nodes, int) or num_nodes < 0:
        raise ValueError(f"num_nodes must be a non-negative integer, got {num_nodes!r}")
    _check_shape("edges", edges, (None, 2))
    _check_indices("edges", edges, num_nodes)
    parent = torch.arange(num_nodes, dtype=torch.int32, device=edges.device)
    labels = _alloc(edges, (num_nodes,), torch.int64)
    _native("connected_components", edges.contiguous(), len(edges), edges.dtype == torch.int64,
            num_nodes, parent, labels, _stream(edges))
    return labels


def edge_collapse_checks(vertices: torch.Tensor, faces: torch.Tensor, edges: torch.Tensor,
                         positions: torch.Tensor, cos_threshold: float = 0.0
                         ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    v, e = vertices.shape[0], edges.shape[0]
    for name, value, shape in (("vertices", vertices, (None, 3)), ("faces", faces, (None, 3)),
                               ("edges", edges, (None, 2)), ("positions", positions, (e, 3))):
        _check_shape(name, value, shape)
    _check_indices("faces", faces, v)
    _check_indices("edges", edges, v)
    faces = faces.int().contiguous()
    offsets = torch.zeros(v + 1, dtype=torch.int32, device=vertices.device)
    torch.bincount(faces.flatten(), minlength=v).cumsum(0, out=offsets[1:])
    cursor = torch.zeros_like(offsets[1:])
    fan = _alloc(vertices, (faces.numel(),), torch.int32)
    result = tuple(_alloc(vertices, (e,), dtype) for dtype in (torch.int32, torch.float32, torch.bool))
    _native("edge_collapse_checks", vertices.contiguous(), faces, offsets, cursor, fan, edges.int().contiguous(),
            positions.contiguous(), faces.numel(), e, cos_threshold, *result, _stream(vertices))
    return result


def min_cut(nbr: torch.Tensor, cap: torch.Tensor, s_cap: torch.Tensor, t_cap: torch.Tensor,
            relabel_every: int = 64) -> torch.Tensor:
    n, slots = nbr.shape
    if slots > 128:
        raise ValueError(f"nbr can have at most 128 slots per node (reverse slots are int8), got {slots}")
    _check_shape("cap", cap, (n, slots))
    _check_shape("s_cap", s_cap, (n,))
    _check_shape("t_cap", t_cap, (n,))
    _check_indices("nbr", nbr, n, -1)
    if not n:
        return _alloc(nbr, (0,), torch.bool)
    nbr, cap = nbr.int().contiguous(), cap.contiguous()
    excess, sink = s_cap.clone(), t_cap.clone()
    residual = torch.empty_like(cap)
    reverse = _alloc(nbr, nbr.shape, torch.int8)
    heights, next_heights, pending, alternate = (_alloc(nbr, (n,), torch.int32) for _ in range(4))
    queued = torch.zeros_like(heights)
    active, count, next_count = (torch.zeros(1, device=nbr.device, dtype=torch.int32) for _ in range(3))
    pushes = torch.zeros_like(cap)
    bfs = _alloc(nbr, (2, n), torch.int32)
    bfs_count = torch.zeros(2, device=nbr.device, dtype=torch.int32)
    tol = 1e-12 * float(cap.max()) if cap.numel() else 0.0
    limit, stream = n + 2, _stream(nbr)

    def relabel():
        _native("min_cut_global_relabel", n, slots, nbr, reverse, residual, sink,
                tol, limit, heights, bfs, bfs_count, stream)

    _native("min_cut_init", n, slots, nbr, cap, residual, reverse, stream)
    step = 0
    while True:
        if step % relabel_every == 0:
            relabel()
            _native("min_cut_rebuild_active", n, excess, heights, tol, limit, pending, count, queued, stream)
            if not count.item():
                break
        _native("min_cut_iterate", n, slots, nbr, reverse, residual, excess, sink, heights, pushes,
                next_heights, tol, limit, pending, count, alternate, next_count, queued, active, stream)
        pending, alternate = alternate, pending
        count, next_count = next_count, count
        if not active.item():
            break
        step += 1
    relabel()
    return heights >= limit


def delaunay3d(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _check_shape("points", points, (None, 3))
    n = len(points)
    if not n:
        raise ValueError("delaunay3d needs at least one point")
    stream = _stream(points)
    dev = points.device
    rng = torch.Generator(device=dev).manual_seed(0)
    xyz = _alloc(points, (n + 4, 3), torch.float64)
    xyz[:n] = points
    lo, hi = xyz[:n].amin(0), xyz[:n].amax(0)
    radius, magnitude = torch.stack(((hi - lo).norm() * 0.5, xyz[:n].abs().amax())).tolist()
    jitter = 1e-10 * max(radius, magnitude, 1e-12)
    xyz[:n].add_((2 * torch.rand((n, 3), dtype=xyz.dtype, device=dev, generator=rng) - 1) * jitter)
    corners = xyz.new_tensor(((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)))
    xyz[n:] = (lo + hi) * 0.5 + 20 * max(radius, 10 * jitter) * corners

    limit, unclaimed = 2**29, 2**31 - 1
    capacity = min(8 * n + 64, limit)
    size = 1

    def filled(shape, value, dtype=torch.int32):
        return torch.full(shape, value, device=dev, dtype=dtype)

    cells = filled((capacity, 4), -1)
    cells[0] = cells.new_tensor((n, n + 1, n + 3, n + 2))
    adj = filled(cells.shape, -1)
    alive = filled((capacity,), 0, torch.uint8)
    alive[0] = 1
    pending = filled((4 * capacity,), 0, torch.uint8)
    locations = filled((n,), 0)
    priority = torch.randperm(n, device=dev, generator=rng).int()
    by_priority = priority.argsort().int()

    def grow(need):
        nonlocal capacity, cells, adj, alive, pending
        if need > limit:
            raise ValueError(f"delaunay3d: {n} points need more than {limit} tets")
        if need > capacity:
            added = min(max(need, capacity * 3 // 2), limit) - capacity
            cells = torch.cat((cells, filled((added, 4), -1)))
            adj = torch.cat((adj, filled((added, 4), -1)))
            alive = torch.cat((alive, filled((added,), 0, torch.uint8)))
            pending = torch.cat((pending, filled((4 * added,), 0, torch.uint8)))
            capacity += added

    def offsets(mask):
        return mask.cumsum(0, dtype=torch.int32) - mask.int()

    def flip(active):
        nonlocal size
        for _ in range(256):
            flags = active[:size] * alive[:size]
            ids = flags.nonzero().flatten().int()
            if not len(ids):
                break
            count = 4 * len(ids)
            info, cn, cm, run = [_alloc(points, (count,), torch.int32) for _ in range(4)]
            owner = filled((size,), unclaimed)
            active = filled((capacity,), 0, torch.uint8)
            _native("delaunay_flip_detect", len(ids), ids, flags, cells, adj, xyz,
                    info, cn, cm, owner, active, stream)
            _native("delaunay_flip_decide", count, ids, info, cn, cm, owner, run, active, stream)
            ran, split = run.ne(0), (run & 3).eq(1)
            changed, added = torch.stack((ran.sum(), split.sum())).tolist()
            if not changed:
                break
            grow(size + added)
            if capacity > len(active):
                active = torch.cat((active, filled((capacity - len(active),), 0, torch.uint8)))
            flipped = filled((size,), 0)
            redirects = _alloc(points, (4 * size,), torch.int32)
            new_cells = _alloc(points, (3 * changed,), torch.int32)
            _native("delaunay_flip_execute", count, ids, run, cn, cm, offsets(split), offsets(ran),
                    size, xyz, cells, adj, alive, flipped, redirects, pending, new_cells, active, stream)
            _native("delaunay_flip_fixup", changed, new_cells, flipped, redirects, adj, pending, stream)
            _native("delaunay_relocate_flip", n, flipped, new_cells, cells, xyz, locations, stream)
            size += added

    def compact(rows):
        index = alive[:size].cumsum(0, dtype=torch.int32) - 1
        output, neighbors = (filled((rows, 4), -1) for _ in range(2))
        _native("delaunay_compact", size, alive, index, cells, adj, output, neighbors, stream)
        return index, output, neighbors

    while True:
        votes = filled((size,), unclaimed)
        _native("delaunay_vote", locations, priority, n, votes, stream)
        chosen = votes.ne(unclaimed)
        selected = int(chosen.sum())
        if not selected:
            break
        prefix = offsets(chosen)
        grow(size + 3 * selected)
        active = filled((capacity,), 0, torch.uint8)
        _native("delaunay_split", size, votes, prefix, by_priority, cells, adj, alive, locations, active, stream)
        _native("delaunay_relocate_split", n, votes, prefix, size, cells, xyz, locations, stream)
        size += 3 * selected
        flip(active)
        live = int(alive[:size].sum())
        if live * 4 < size * 3:
            index, cells, adj = compact(capacity)
            locations.copy_(torch.where(locations >= 0, index[locations.clamp_min(0)], locations))
            alive.zero_()
            alive[:live] = 1
            size = live
    flip(alive.clone())
    _, cells, adj = compact(int(alive[:size].sum()))
    return xyz, cells, torch.where(adj >= 0, adj >> 2, adj)
