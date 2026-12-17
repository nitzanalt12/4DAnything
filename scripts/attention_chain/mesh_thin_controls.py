"""Select surface controls with deterministic geodesic FPS and thickness weighting."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw
from scipy.sparse.csgraph import dijkstra

from attention_chain import evaluate
from attention_chain.geometry import graph, rigid_transfer
from attention_chain.mesh_b_density import lower_mesh_metrics


VARIANTS = ('A', 'B', 'B_geo', 'B_thin')


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def thickness(vertices, faces, components, scale):
    """Use opposing surface hits as local diameter estimates, with invalid-hit rejection."""
    triangles = vertices[faces]
    area_normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], area_normals)
    normals = normalize(normals)
    tangent = normalize(np.cross(normals, np.eye(3)[np.abs(normals).argmin(1)]))
    bitangent = np.cross(normals, tangent)
    surface = evaluate.closest_scene(vertices, faces)
    estimates = []
    epsilon = scale*1e-4
    for sign in (-1, 1):
        samples = []
        for offset in (0, .27*tangent, -.27*tangent, .27*bitangent, -.27*bitangent):
            direction = normalize(sign*normals+offset)
            origin = vertices + epsilon*direction
            data = surface.cast_rays(o3d.core.Tensor(np.column_stack((origin, direction)).astype(np.float32)), nthreads=8)
            distance = data['t_hit'].numpy()
            primitive = data['primitive_ids'].numpy().astype(np.int64)
            opposite = np.einsum('ij,ij->i', normals, data['primitive_normals'].numpy()) < -.35
            same_component = components[faces[np.minimum(primitive, len(faces)-1), 0]] == components
            valid = np.isfinite(distance) & (distance > scale*.004) & opposite & same_component
            samples.append(np.where(valid, distance+epsilon, np.nan))
        sample = np.asarray(samples)
        valid_count = np.isfinite(sample).sum(0)
        diameters = np.full(len(vertices), np.inf)
        reliable = valid_count >= 3
        diameters[reliable] = np.nanmedian(sample[:, reliable], axis=0)
        estimates.append(diameters)
    return np.minimum(*estimates)


def sample(adjacency, vertices, components, importance, budget, k, sigma):
    """Exact graph shortest paths, sharing each FPS pass with the k-neighbor lookup."""
    count = len(vertices)
    seeds = []
    for label in np.unique(components):
        ids = np.flatnonzero(components == label)
        center = vertices[ids].mean(0)
        seeds.append(ids[np.argmin(np.linalg.norm(vertices[ids]-center, axis=1))])
    if not len(seeds) <= budget <= count:
        raise ValueError('Control budget must cover each connected component')
    indices = np.zeros((count, k), dtype=np.int32)
    distances = np.full((count, k), np.inf)
    nearest = np.full(count, np.inf)
    rows = np.arange(count)
    chosen = np.empty(budget, dtype=np.int64)
    for i in range(budget):
        vertex = seeds[i] if i < len(seeds) else int(np.argmax(nearest*importance))
        chosen[i] = vertex
        distance = dijkstra(adjacency, directed=False, indices=vertex)
        nearest = np.minimum(nearest, distance)
        worst = distances.argmax(1)
        update = distance < distances[rows, worst]
        distances[rows[update], worst[update]] = distance[update]
        indices[rows[update], worst[update]] = i
        if (i+1)%128 == 0:
            print(f'Controls sampled {i+1}/{budget}', flush=True)
    scaled_sq = (distances / sigma)**2
    weights = np.exp(-.5 * (scaled_sq - scaled_sq.min(1, keepdims=True)))
    weights /= weights.sum(1, keepdims=True)
    if len(np.unique(chosen)) != budget or not np.isfinite(weights).all():
        raise ValueError('Invalid control selection or unbound vertex')
    return chosen, indices, weights, nearest


def sampling_preview(output, sets, vertices, faces, p, fixed=False):
    from anything4d.render.gaussians import intrinsics, layout_matrix, look_at
    from attention_chain.mesh_preview import HEIGHT, WIDTH, mesh_panel, rays, scene

    anchor = p['anchor']
    layout = json.loads(Path(p['layout']).read_text())['layout']
    with np.load(Path(p['precompute'])/'cameras.npz') as data:
        K = data['intrinsics'][anchor].copy()
        width, height = data['image_size']
    K[0] *= WIDTH/width
    K[1] *= HEIGHT/height
    A, b, s = layout_matrix(layout[anchor])
    if fixed:
        basis, _, _ = layout_matrix(layout[0])
        up = basis.T @ [0., -1., 0.]
        direction = basis.T @ [0., 0., 1.]
        lo, hi = np.percentile(vertices, [.15, 99.85], axis=0)
        center, radius = (lo+hi)/2, np.linalg.norm(hi-lo)/2
        view = look_at(center-4.9*radius*direction+.12*radius*up, center, up)
        A, b, s, K = view[:3,:3], view[:3,3], 1., intrinsics(WIDTH,HEIGHT)
    camera = rays(A,b,s,K)
    tri = o3d.core.Tensor(faces.astype(np.uint32))
    surface = scene(vertices, tri)
    camera_xyz = (vertices*s) @ A.T + b
    valid = camera_xyz[:, 2] > 0
    uv = camera_xyz[:, :2]/np.maximum(camera_xyz[:, 2:3], 1e-8)*K.diagonal()[:2]+K[:2, 2]
    # Check line of sight in object space before marking a control.
    eye = -b @ A/s
    panels = []
    for name, chosen in sets.items():
        tile = Image.fromarray(mesh_panel(surface, camera, A, f'{name} | {len(chosen)} controls'))
        draw = ImageDraw.Draw(tile)
        direction = vertices[chosen]-eye
        cast = np.column_stack((np.broadcast_to(eye, direction.shape), direction)).astype(np.float32)
        hit = surface.cast_rays(o3d.core.Tensor(cast), nthreads=8)['t_hit'].numpy()
        visible = valid[chosen] & np.isfinite(hit) & (np.abs(hit-1) <= .02)
        for x,y in uv[chosen[visible]]:
            if 2 <= x < WIDTH-2 and 24 <= y < HEIGHT-2:
                draw.ellipse((x-2,y-2,x+2,y+2), fill='#ffcb55', outline='#542b00')
        panels.append(np.asarray(tile))
    name = 'sampling_side.png' if fixed else 'sampling.png'
    Image.fromarray(np.concatenate(panels, axis=1)).save(output/name)


def thin_motion_metrics(output):
    """Track edge stretch and deviations from the dense field on the selected region."""
    p = json.loads((output/'protocol.json').read_text())
    with np.load(output/'thickness.npz') as data:
        thin = data['thin']
    with np.load(output/'anchor.npz') as data:
        faces = data['faces']
        rest = data['vertices']
    edges = np.unique(np.sort(np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),1),axis=0)
    edges = edges[thin[edges].all(1)]
    i,j = edges.T
    anchor_length = np.linalg.norm(rest[i]-rest[j], axis=-1)
    active = anchor_length > 1e-9
    i, j, anchor_length = i[active], j[active], anchor_length[active]
    with np.load(output/'A.npz') as data:
        dense = data['vertices'][:,thin]
    result = {}
    for name in VARIANTS:
        with np.load(output/f'{name}.npz') as data:
            vertices = data['vertices']
        error = np.linalg.norm(vertices[:,thin]-dense, axis=-1)/p['scale']
        lengths = np.linalg.norm(vertices[:,i]-vertices[:,j], axis=-1)
        previous = lengths[:-1]
        ratio = np.divide(lengths[1:], previous, where=previous>1e-10, out=np.ones_like(previous))
        result[name] = {
            'distance_to_dense_A_p95_mean': float(np.percentile(error,95,axis=1).mean()),
            'relative_stretch_from_anchor_p95_mean': (
                float(np.percentile(np.abs(lengths/anchor_length-1),95,axis=1).mean()) if len(i) else None),
            'relative_edge_step_p95_mean': (
                float(np.percentile(np.abs(ratio-1),95,axis=1).mean()) if ratio.size else None),
        }
    (output/'thin_motion_metrics.json').write_text(json.dumps({
        'region': 'Bottom thickness quintile of measured vertices on the main anchor component',
        'edges': len(i), 'variants': result,
    }, indent=2))


def run(source, output, preview=False):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Use an empty output directory for this comparison')
    p = json.loads((source/'protocol.json').read_text())
    with np.load(source/'anchor.npz') as data:
        rest, faces = data['vertices'], data['faces']
    with np.load(source/'landmarks.npz') as data:
        baseline = data['vertex_ids']
    with np.load(source/'A.npz') as data:
        targets = data['vertices']
        if not np.array_equal(data['faces'], faces):
            raise ValueError('NodeField targets do not match the canonical mesh')
    with np.load(source/'node_tracks.npz') as data:
        if (not np.array_equal(data['landmark_vertex_ids'], baseline) or
                not np.allclose(targets[:, baseline], data['tracks'], atol=2e-5, rtol=0)):
            raise ValueError('Cached NodeField targets disagree with original B')
    with np.load(source/'neighborhoods.npz') as data:
        k, sigma = data['indices'].shape[1], float(data['sigma'])
    adjacency, components, _ = graph(rest, faces)
    diameter = thickness(rest, faces, components, p['scale'])
    # Robust mesh-wide scale from the main body. Never prioritize unmeasured
    # thickness or promote disconnected debris solely because it is small.
    dominant = components == np.bincount(components).argmax()
    measured = np.isfinite(diameter)
    usable = measured & dominant
    if not usable.any():
        raise ValueError('No valid opposing-surface thickness measurements')
    usual = np.median(diameter[usable])
    emphasis = np.ones(len(rest))
    emphasis[usable] = np.clip((usual / diameter[usable])**.7, .85, 3.)
    thin = usable & (diameter <= np.quantile(diameter[usable], .2))
    print(f'Valid main-body thickness on {usable.sum()}/{dominant.sum()} vertices', flush=True)
    controls = {'B': baseline}
    coverage = {'B': dijkstra(adjacency, directed=False, indices=baseline, min_only=True)}
    for name, score in (('B_geo', np.ones(len(rest))), ('B_thin', emphasis)):
        record = output/f'{name}_controls.npz'
        ids, idx, weights, distance = sample(adjacency, rest, components, score, len(baseline), k, sigma)
        np.savez_compressed(record, ids=ids, indices=idx, weights=weights, distance=distance)
        controls[name] = ids
        coverage[name] = distance
    info = {
        'controls': len(baseline), 'neighbors': k, 'shared_sigma': sigma,
        'frames': p['frames'], 'anchor': p['anchor'],
        'valid_thickness_fraction_main_component': float(usable.sum()/dominant.sum()),
        'thin_region': 'Lowest 20% of measured thickness on the main component',
        'variants': {name: {
            'points_in_thin_region': int(thin[ids].sum()),
            'thin_geodesic_coverage_p95': float(np.percentile(coverage[name][thin],95)/p['scale']),
            'main_component_geodesic_coverage_p95': float(np.percentile(coverage[name][dominant],95)/p['scale']),
        } for name, ids in controls.items()},
    }
    (output/'sampling.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)
    np.savez_compressed(output/'thickness.npz', diameter=diameter, importance=emphasis, thin=thin)
    for name in ('B_geo', 'B_thin'):
        destination = output/f'{name}.npz'
        with np.load(output/f'{name}_controls.npz') as data:
            ids, idx, weights = (data[k] for k in ('ids','indices','weights'))
        moved, _ = rigid_transfer(rest, rest[ids], targets[:,ids], idx, weights)
        if not np.isfinite(moved).all() or moved.shape != targets.shape:
            raise ValueError(f'Invalid mesh produced for {name}')
        tmp = output/f'{name}.tmp.npz'
        np.savez_compressed(tmp, vertices=moved, faces=faces)
        tmp.replace(destination)
    for name in ('A.npz','B.npz','protocol.json','anchor.npz'):
        if not (output/name).exists():
            (output/name).symlink_to((source/name).resolve())
    thin_motion_metrics(output)
    if preview:
        from attention_chain.mesh_preview import render

        sampling_preview(output, controls, rest, faces, p)
        sampling_preview(output, controls, rest, faces, p, fixed=True)
        lower_mesh_metrics(output, VARIANTS)
        render(source, output, False, variants=VARIANTS)
    if p.get('reference_meshes'):
        evaluate.run(output, variants=VARIANTS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--preview', action='store_true', help='render with the saved layout and calibrated cameras')
    args = parser.parse_args()
    run(args.source, args.output, args.preview)
