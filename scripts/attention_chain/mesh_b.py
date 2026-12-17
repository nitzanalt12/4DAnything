"""Build a reproducible A/B mesh comparison from 4DAnything NodeField motion."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from attention_chain.geometry import landmarks, neighborhoods, rigid_transfer


def read_motion(args):
    if args.mesh_sequence:
        with np.load(args.mesh_sequence) as data:
            anchor = int(data['canonical_frame']) if 'canonical_frame' in data else args.anchor
            return data['vertices_canonical'], data['faces'], data['vertices_object'], anchor
    if args.anchor_mesh:
        with np.load(args.anchor_mesh) as anchor_data, np.load(args.dense_motion) as dense:
            if not np.array_equal(anchor_data['faces'], dense['faces']):
                raise ValueError('Anchor and dense motion must have identical faces')
            return anchor_data['vertices'], anchor_data['faces'], dense['vertices'], args.anchor

    from attention_chain.nodefield_mesh import read_reconstruction

    return read_reconstruction(args.recon, args.workspace, args.decoder_checkpoint,
                               args.anchor, args.reference_meshes)


def run(args):
    rest, faces, dense, anchor = read_motion(args)
    if dense.ndim != 3 or dense.shape[1:] != rest.shape or not 0 <= anchor < len(dense):
        raise ValueError('Dense motion must contain one position per anchor vertex in each frame')
    if not (np.isfinite(rest).all() and np.isfinite(dense).all()):
        raise ValueError('Mesh positions must be finite')
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0 or
            not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(rest)):
        raise ValueError('Expected valid triangular mesh faces')
    scale = args.scale if args.scale is not None else float(np.linalg.norm(np.ptp(rest, axis=0)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Expected a positive, finite object scale')

    adjacency, components, _, ids = landmarks(rest, faces, budget=args.controls)
    if not 1 <= args.neighbors <= len(ids):
        raise ValueError('Neighbors must be between one and the number of controls')
    indices, weights, sigma = neighborhoods(adjacency, rest, ids, k=args.neighbors)
    tracks = dense[:, ids]
    moved, fallback = rigid_transfer(rest, rest[ids], tracks, indices, weights)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'anchor.npz', vertices=rest, faces=faces)
    np.savez_compressed(output / 'A.npz', vertices=dense, faces=faces)
    np.savez_compressed(output / 'B.npz', vertices=moved, faces=faces)
    np.savez_compressed(output / 'landmarks.npz', vertex_ids=ids, points=rest[ids], components=components)
    np.savez_compressed(output / 'node_tracks.npz', tracks=tracks, landmark_vertex_ids=ids)
    np.savez_compressed(output / 'neighborhoods.npz', indices=indices, weights=weights, sigma=sigma)
    diagnostics = {'B_translation_fallback_per_frame': fallback}

    if args.euclidean:
        distances, euclidean = cKDTree(rest[ids]).query(rest, k=args.neighbors)
        distances = distances.reshape(len(rest), args.neighbors)
        euclidean = euclidean.reshape(distances.shape)
        scaled_sq = (distances / sigma)**2
        euclidean_weights = np.exp(-.5 * (scaled_sq - scaled_sq[:, :1]))
        euclidean_weights /= euclidean_weights.sum(1, keepdims=True)
        moved, fallback = rigid_transfer(rest, rest[ids], tracks, euclidean, euclidean_weights)
        np.savez_compressed(output / 'B_euclidean.npz', vertices=moved, faces=faces)
        diagnostics['B_euclidean_translation_fallback_per_frame'] = fallback

    protocol = {
        'sequence': output.name,
        'frames': len(dense),
        'anchor': anchor,
        'scale': scale,
        'fps': args.fps,
        'landmarks': len(ids),
        'neighbors': args.neighbors,
        'sampling_seed': 20261208,
        'surface_samples': 8192,
        'reference_meshes': str(args.reference_meshes.resolve()) if args.reference_meshes else None,
        'layout': str(args.layout.resolve()) if args.layout else None,
        'precompute': str(args.precompute.resolve()) if args.precompute else None,
    }
    (output / 'geometry_validation.json').write_text(json.dumps(diagnostics, indent=2))
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--mesh-sequence', type=Path, help='mesh-transfer sequence.npz')
    inputs.add_argument('--anchor-mesh', type=Path, help='anchor.npz used with --dense-motion')
    inputs.add_argument('--recon', type=Path, help='normal 4DAnything recon directory containing slat.npz')
    parser.add_argument('--dense-motion', type=Path, help='A.npz with dense NodeField output')
    parser.add_argument('--anchor', type=int, default=0, help='anchor for cached meshes; recon uses meta.json')
    parser.add_argument('--workspace', type=Path, default=Path('checkpoints/sam3d_objscale'))
    parser.add_argument('--decoder-checkpoint', type=Path, default=Path('checkpoints/4danything/decoder.pt'))
    parser.add_argument('--controls', type=int, default=512)
    parser.add_argument('--neighbors', type=int, default=16)
    parser.add_argument('--fps', type=float, default=24)
    parser.add_argument('--scale', type=float, help='common object scale; defaults to anchor bounding-box diagonal')
    parser.add_argument('--euclidean', action='store_true', help='also compare Euclidean neighborhoods')
    parser.add_argument('--reference-meshes', type=Path, help='optional framewise mesh directory for evaluation')
    parser.add_argument('--layout', type=Path, help='optional layout.json for previews')
    parser.add_argument('--precompute', type=Path, help='optional precompute directory for previews')
    args = parser.parse_args()
    if bool(args.anchor_mesh) != bool(args.dense_motion):
        parser.error('--anchor-mesh and --dense-motion must be used together')
    if args.controls < 1 or not np.isfinite(args.fps) or args.fps <= 0:
        parser.error('controls and fps must be positive')
    if args.recon:
        args.layout = args.layout or args.recon / 'layout.json'
        args.precompute = args.precompute or args.recon.parent / 'precompute'
    run(args)


if __name__ == '__main__':
    main()
