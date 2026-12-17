"""Compare numbers of control vertices in B with fixed mesh topology and motion."""
import argparse
import json
from pathlib import Path

import numpy as np

from attention_chain import evaluate
from attention_chain.geometry import extend_landmarks, graph, neighborhoods, rigid_transfer


def lower_mesh_metrics(output, variants=('A', 'B128', 'B', 'B1024')):
    """Measure frame-to-frame strain on edges in the lower image region of the anchor."""
    from anything4d.render.gaussians import layout_matrix

    p = json.loads((output/'protocol.json').read_text())
    anchor = p['anchor']
    poses = json.loads(Path(p['layout']).read_text())['layout']
    with np.load(output/'anchor.npz') as data:
        rest, faces = data['vertices'], data['faces']
    with np.load(Path(p['precompute'])/'cameras.npz') as data:
        K = data['intrinsics'][anchor]
    A, b, scale = layout_matrix(poses[anchor])
    xyz = (rest*scale) @ A.T + b
    y = xyz[:, 1]/xyz[:, 2]*K[1, 1] + K[1, 2]
    low = y >= np.quantile(y, .8)
    edges = np.unique(np.sort(np.concatenate((faces[:,[0,1]], faces[:,[1,2]], faces[:,[2,0]])), axis=1), axis=0)
    edges = edges[low[edges].all(1)]
    result = {}
    for name in variants:
        with np.load(output/f'{name}.npz') as data:
            vertices = data['vertices']
        lengths = np.linalg.norm(vertices[:,edges[:,0]]-vertices[:,edges[:,1]], axis=-1)
        ratio = np.divide(lengths[1:], lengths[:-1], out=np.ones_like(lengths[1:]), where=lengths[:-1]>1e-10)
        result[name] = float(np.percentile(np.abs(ratio-1),95,axis=1).mean())
    (output/'lower_mesh_metrics.json').write_text(json.dumps({
        'region': 'Edges connecting vertices in the bottom 20% of projected vertex heights at the anchor. Includes limbs and other nearby geometry.',
        'edge_count': len(edges), 'mean_frame_p95_relative_edge_change': result,
    }, indent=2))


def run(source, output, preview=False):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Use an empty output directory for this comparison')
    p = json.loads((source/'protocol.json').read_text())
    with np.load(source/'anchor.npz') as data:
        rest, faces = data['vertices'], data['faces']
    with np.load(source/'landmarks.npz') as data:
        original = data['vertex_ids']
    with np.load(source/'A.npz') as data:
        targets = data['vertices']
        if not np.array_equal(data['faces'], faces):
            raise ValueError('NodeField targets do not match the canonical mesh topology')
    with np.load(source/'node_tracks.npz') as data:
        if not np.array_equal(data['landmark_vertex_ids'], original):
            raise ValueError('Control IDs are inconsistent')
        error = float(np.max(np.abs(targets[:, original] - data['tracks'])))
    if len(rest) < 1024:
        raise ValueError('Density sweep requires at least 1024 mesh vertices')
    if len(original) != 512 or error > 2e-5:
        raise ValueError(f'Saved A and B motion differ by {error}')
    with np.load(source/'neighborhoods.npz') as data:
        k, sigma = data['indices'].shape[1], float(data['sigma'])
    for filename in ('protocol.json', 'anchor.npz', 'A.npz', 'B.npz'):
        destination = output/filename
        if not destination.exists():
            destination.symlink_to((source/filename).resolve())

    ids = extend_landmarks(rest, original, 1024)
    adjacency, components, _ = graph(rest, faces)
    info = {'frames': p['frames'], 'vertices_per_frame': len(rest), 'neighbors_per_vertex': k,
            'max_A_vs_B_motion_error_on_original_controls': error,
            'variants': {'B': {'controls': 512, 'sigma': sigma}},
            'note': 'A is direct NodeField motion at all vertices. B variants use nested control sets with the same NodeField motion, geodesic neighbors, and the existing density-adaptive interpolation rule.'}
    for budget in (128, 1024):
        chosen = ids[:budget]
        if len(np.unique(components[chosen])) != len(np.unique(components)):
            raise ValueError(f'{budget}-point control set dropped a connected component')
        idx, weight, sigma = neighborhoods(adjacency, rest, chosen, k=k)
        vertices, fallback = rigid_transfer(rest, rest[chosen], targets[:, chosen], idx, weight)
        if vertices.shape != targets.shape or not np.isfinite(vertices).all():
            raise RuntimeError('Invalid transferred mesh')
        name = f'B{budget}'
        np.savez_compressed(output/f'{name}.npz', vertices=vertices, faces=faces)
        info['variants'][name] = {'controls': budget, 'sigma': float(sigma),
                                  'mean_translation_only_fraction': float(np.mean(fallback)/len(rest))}
    (output/'configuration.json').write_text(json.dumps(info, indent=2))
    variants = ('A', 'B128', 'B', 'B1024')
    if preview:
        from attention_chain.mesh_preview import render

        lower_mesh_metrics(output)
        render(source, output, False, variants=variants)
    if p.get('reference_meshes'):
        evaluate.run(output, variants=variants)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--preview', action='store_true', help='render with the saved layout and calibrated cameras')
    args = parser.parse_args()
    run(args.source, args.output, args.preview)
