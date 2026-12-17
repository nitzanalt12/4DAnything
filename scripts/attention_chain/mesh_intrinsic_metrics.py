"""Evaluate fixed-topology mesh animations without a camera or reference masks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from attention_chain.geometry import graph


def topology(vertices, faces):
    _, component, _ = graph(vertices, faces)
    oriented = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    face_ids = np.tile(np.arange(len(faces)), 3)
    key, inverse, count = np.unique(np.sort(oriented, axis=1), axis=0,
                                    return_inverse=True, return_counts=True)
    winding = np.bincount(inverse, weights=np.where(oriented[:,0] < oriented[:,1], 1, -1))
    order = np.argsort(inverse, kind='stable')
    starts = np.cumsum(count) - count
    shared = starts[count == 2]
    neighbors = face_ids[order[np.column_stack((shared, shared+1))]]
    irregular = (count != 2) | (winding != 0) | (key[:, 0] == key[:, 1])
    closed = np.ones(component.max()+1, dtype=bool)
    closed[component[key[irregular, 0]]] = False
    return component, key[count == 2], neighbors, closed


def face_data(vertices, faces):
    tri = vertices[faces]
    cross = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    double_area = np.linalg.norm(cross, axis=-1)
    normal = cross/np.maximum(double_area[:,None], 1e-20)
    return tri, double_area, normal


def weighted_p95(value, weight, good):
    value, weight = value[good], weight[good]
    if not len(value):
        return float('nan')
    order = np.argsort(value)
    cumulative = np.cumsum(weight[order], dtype=np.float64)
    if cumulative[-1] <= 0:
        return float('nan')
    return float(value[order[np.searchsorted(cumulative, .95*cumulative[-1])]])


def angles(a,b):
    cross = np.cross(a,b)
    return np.arctan2(np.linalg.norm(cross,axis=-1), np.einsum('ij,ij->i', a,b))


def rotation_to_rest(frame, rest):
    sample = frame-frame.mean(axis=0)
    u, _, vh = np.linalg.svd(sample.T@rest)
    if np.linalg.det(u@vh) < 0:
        u[:, -1] *= -1
    return u@vh


def signed_volumes(triangles, face_component, component_count):
    # Center the computation for numerical stability; volumes of closed surfaces
    # are invariant to this translation. Preserve each component's orientation.
    v = triangles.astype(np.float64)
    v -= v[0, 0].copy()
    terms = np.einsum('ij,ij->i', v[:,0],np.cross(v[:,1],v[:,2]))/6
    return np.bincount(face_component, weights=terms, minlength=component_count)


def write_csv(path, rows):
    with path.open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(source, output, variants):
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((source/'protocol.json').read_text())
    with np.load(source/'anchor.npz') as anchor:
        rest, faces = anchor['vertices'], anchor['faces']
    component, edges, adj, closed = topology(rest, faces)
    face_component = component[faces[:,0]]
    rest_tri, area, base_normals = face_data(rest,faces)
    # Fixed anchor weights ensure high resolution regions are not overcounted,
    # and that a stretched face cannot grant itself extra weight.
    main = int(np.argmax(np.bincount(face_component, weights=area, minlength=len(closed))))
    body = face_component == main
    body_adj = body[adj[:,0]]
    base_volume = signed_volumes(rest_tri,face_component,len(closed))
    anchor_fold = angles(base_normals[adj[:,0]],base_normals[adj[:,1]])
    edge_weights = np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]], axis=1)
    thin_path = source/'thickness.npz'
    if thin_path.exists():
        with np.load(thin_path) as data:
            thin = data['thin']
    else:
        thin = np.zeros(len(rest),dtype=bool)
    thin_face = thin[faces].all(1) & body
    regions = {'main':body}
    if thin_face.any():
        regions['thin'] = thin_face
    sample_ids = np.flatnonzero(component==main)[::max(1,np.count_nonzero(component==main)//8192)]
    reference = rest[sample_ids].astype(np.float64)
    reference -= reference.mean(0)
    rows = []
    for name in variants:
        with np.load(source/f'{name}.npz') as data:
            vertices = data['vertices']
            if vertices.shape != (protocol['frames'],len(rest),3) or not np.array_equal(data['faces'],faces):
                raise ValueError(f'{name} does not have the expected frames or topology')
        previous_normal = previous_valid = previous_fold = previous_fold_valid = previous_turn = previous_turn_valid = None
        for index, frame in enumerate(vertices):
            tri, frame_area, normals = face_data(frame,faces)
            valid = (area>1e-12)&(frame_area>1e-12)&np.isfinite(frame_area)
            vol = signed_volumes(tri,face_component,len(closed))
            main_ratio = vol[main]/base_volume[main] if closed[main] and abs(base_volume[main])>1e-12 else None
            folded = angles(normals[adj[:,0]], normals[adj[:,1]])
            edge_valid = valid[adj].all(1) & body_adj
            aligned = normals@rotation_to_rest(frame[sample_ids].astype(np.float64),reference)
            turn = turn_valid = None
            if previous_normal is not None:
                radians = angles(previous_normal,aligned)
                axis = np.cross(previous_normal,aligned)
                turn = axis/np.maximum(np.linalg.norm(axis,axis=-1,keepdims=True),1e-12)*radians[:,None]
                turn_valid = valid & previous_valid & (radians < np.pi-1e-5)
            row = {'variant':name,'frame':index,
                   'main_volume_change_pct': None if main_ratio is None else 100*(main_ratio-1),
                   'sum_of_closed_volumes_change_pct': float(100*(np.abs(vol[closed]).sum()/np.abs(base_volume[closed]).sum()-1)) if np.abs(base_volume[closed]).sum()>1e-12 else None,
                   'closed_component_orientation_flips':int(np.count_nonzero((vol*base_volume<0)&closed)),
                   'spatial_dihedral_p95_deg':np.degrees(weighted_p95(folded,edge_weights,edge_valid)),
                   'change_from_anchor_dihedral_p95_deg':np.degrees(weighted_p95(np.abs(folded-anchor_fold),edge_weights,edge_valid)),
                   'dihedral_step_p95_deg':np.degrees(weighted_p95(np.abs(folded-previous_fold),edge_weights,edge_valid & previous_fold_valid)) if previous_fold is not None else None,
                   'main_nearly_collapsed_area_pct': float(100*area[body & (frame_area<.01*area)].sum()/area[body].sum())}
            for region, subset in regions.items():
                row[f'{region}_normal_step_p95_deg'] = np.degrees(weighted_p95(radians,area,subset & valid & previous_valid)) if turn is not None else None
                row[f'{region}_normal_jolt_p95_deg'] = np.degrees(weighted_p95(np.linalg.norm(turn-previous_turn,axis=-1),area,subset & turn_valid & previous_turn_valid)) if previous_turn is not None else None
            rows.append(row)
            previous_normal, previous_valid, previous_fold, previous_fold_valid = aligned, valid, folded, edge_valid
            previous_turn, previous_turn_valid = turn, turn_valid
        print(protocol['sequence'], name, 'done', flush=True)
    summaries = []
    for name in variants:
        frames = [r for r in rows if r['variant']==name]
        summary = {'variant':name,'frames':len(frames)}
        volume = [abs(r['main_volume_change_pct']) for r in frames if r['main_volume_change_pct'] is not None]
        summary.update({'main_volume_abs_change_mean_pct':float(np.mean(volume)) if volume else None,
                        'main_volume_abs_change_max_pct':float(np.max(volume)) if volume else None})
        for key in frames[0]:
            if key.endswith('_deg') or key=='main_nearly_collapsed_area_pct':
                values = [r[key] for r in frames if r[key] is not None and np.isfinite(r[key])]
                summary[key+'_mean'] = float(np.mean(values)) if values else None
        summary['frames_with_closed_component_orientation_flip'] = sum(bool(r['closed_component_orientation_flips']) for r in frames)
        summaries.append(summary)
    write_csv(output/'intrinsic_per_frame.csv',rows)
    write_csv(output/'intrinsic_summary.csv',summaries)
    (output/'intrinsic_protocol.json').write_text(json.dumps({
        'sequence':protocol['sequence'], 'frames':protocol['frames'],
        'components':len(closed), 'closed_oriented_components':int(closed.sum()),
        'main_component_closed_and_oriented':bool(closed[main]),
        'main_component_area_pct':float(100*area[body].sum()/area.sum()),
        'volume': 'Signed volume relative to undeformed anchor. Edge checks establish oriented closure, not lack of self-intersections. Self-intersections are not tested.',
        'spatial': 'Unsigned angle of adjacent face normals, and angular deviation from the anchor. Edge-length-weighted P95.',
        'temporal': 'Face-normal angular change after a per-frame global rigid alignment. Jolt measures the change in angular motion on successive frames. Anchor-area-weighted P95. Adjacent-face angle change is independently rigid invariant.',
        'thin': 'Faces whose three anchor vertices belong to the measured lower thickness quintile.',
        'aggregation':'First P95 across the surface, then mean over applicable frames.',
    },indent=2))
    make_plot(output, rows, protocol['sequence'], variants)


def make_plot(output, rows, clip, variants):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(3,1,figsize=(10,7),sharex=True,layout='constrained')
    measures = [('main_volume_change_pct','Volume change from anchor (%)'),
                ('main_normal_jolt_p95_deg','Normal jolt P95 (degrees)'),
                ('change_from_anchor_dihedral_p95_deg','Spatial bend change P95 (degrees)')]
    for name in variants:
        frames = [r for r in rows if r['variant']==name]
        for axis,(key,label) in zip(axes,measures):
            axis.plot([r['frame'] for r in frames],[r[key] for r in frames],label=name,linewidth=1.15)
            axis.set_ylabel(label)
            axis.grid(alpha=.25)
    axes[0].axhline(0,color='k',alpha=.3,linestyle=':')
    axes[0].legend(ncol=4)
    axes[-1].set_xlabel('Frame')
    fig.suptitle(f'{clip} | Mesh volume and normal changes')
    fig.savefig(output/'intrinsic_curves.png',dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--variants',nargs='+',default=['A','B','B_geo','B_thin'])
    args = parser.parse_args()
    evaluate(args.source,args.output,args.variants)
