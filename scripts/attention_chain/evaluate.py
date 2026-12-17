"""Shared object-space evaluation: area samples -> exact triangle surface; fixed barycentric acceleration."""
import csv,json
from pathlib import Path
import numpy as np
from attention_chain.geometry import surface_binding,bound_points


def closest_scene(vertices, faces):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene(nthreads=8)
    scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)),
                        o3d.core.Tensor(faces.astype(np.uint32)))
    return scene


def distance(scene,points):
    import open3d as o3d
    return scene.compute_distance(o3d.core.Tensor(points.astype(np.float32))).numpy()

def run(out, variants=None):
    OUT = Path(out)
    p=json.loads((OUT/'protocol.json').read_text());anchor=np.load(OUT/'anchor.npz');rest=anchor['vertices'];faces=anchor['faces']
    T=p['frames']
    names=[x for x in ['A','B','B_euclidean'] if (OUT/f'{x}.npz').exists()] if variants is None else list(variants)
    arrays={x:np.load(OUT/f'{x}.npz')['vertices'] for x in names if x != 'Static'}
    if 'Static' in names:
        arrays['Static']=np.broadcast_to(rest,(T,*rest.shape))
    for x in names:
        if x != 'Static':
            assert np.array_equal(np.load(OUT/f'{x}.npz')['faces'],faces)
        assert arrays[x].shape==(T,len(rest),3)
    fi,bary=surface_binding(rest,faces,p['surface_samples'],p['sampling_seed'])
    np.savez_compressed(OUT/'fixed_surface_binding.npz',face_ids=fi,barycentric=bary)
    tracks={x:np.stack([bound_points(v,faces,fi,bary) for v in arrays[x]]) for x in names}
    edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    prev={};rows=[]
    for t in range(T):
        ref=np.load(Path(p['reference_meshes'])/f'frame_{t:04d}.npz');rv,rf=ref['vertices'],ref['faces'];rs=closest_scene(rv,rf)
        rfi,rb=surface_binding(rv,rf,p['surface_samples'],p['sampling_seed']+t)
        rpoints=bound_points(rv,rf,rfi,rb)
        for name in names:
            v=arrays[name][t];cs=closest_scene(v,faces)
            # Current-area samples, same random seed/budget for each variant.
            cfi,cb=surface_binding(v,faces,p['surface_samples'],p['sampling_seed']+t)
            cpoints=bound_points(v,faces,cfi,cb)
            dcr=distance(rs,cpoints)/p['scale'];drc=distance(cs,rpoints)/p['scale']
            length=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1)
            relative=np.nan;collapsed=0
            if name in prev:
                good=prev[name]>1e-10;collapsed=int((~good).sum())
                relative=float(np.percentile(np.abs(length[good]/prev[name][good]-1),95))
            prev[name]=length
            accel=np.nan
            if 0<t<T-1:accel=float(np.percentile(np.linalg.norm(tracks[name][t+1]-2*tracks[name][t]+tracks[name][t-1],axis=1),95)/p['scale'])
            rows.append({'variant':name,'frame':t,'candidate_to_reference_mean_norm':float(dcr.mean()),'reference_to_candidate_mean_norm':float(drc.mean()),
                         'symmetric_surface_distance_norm':float((dcr.mean()+drc.mean())/2),
                         'surface_distance_p95_norm':float(np.percentile(np.r_[dcr,drc],95)),
                         'edge_fractional_step_p95':relative,'collapsed_previous_edges':collapsed,
                         'surface_acceleration_p95_norm_per_frame2':accel,'surface_acceleration_p95_norm_per_second2':accel*p['fps']**2})
        if t%10==0:print('shared surface evaluation',t,'/',T,flush=True)
    with (OUT/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summaries=[]
    for name in names:
        rr=[r for r in rows if r['variant']==name]
        summaries.append({'variant':name,'frames':len(rr),'surface_distance_mean_norm':float(np.mean([r['symmetric_surface_distance_norm'] for r in rr])),
            'edge_step_p95_mean':float(np.nanmean([r['edge_fractional_step_p95'] for r in rr])),
            'surface_accel_p95_mean_norm_per_frame2':float(np.nanmean([r['surface_acceleration_p95_norm_per_frame2'] for r in rr]))})
    with (OUT/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    (OUT/'summary.json').write_text(json.dumps(summaries,indent=2))
    peaks=set()
    for metric in ['edge_fractional_step_p95','surface_acceleration_p95_norm_per_frame2']:
        for name in names:
            rr=[r for r in rows if r['variant']==name];score=np.nan_to_num([r[metric] for r in rr],nan=-1)
            peaks.add(int(np.argmax(score)))
    (OUT/'peak_frames.json').write_text(json.dumps(sorted(peaks)))
    protocol={'normalization_scale':p['scale'],'alignment':'None, no ICP, no per-frame normalization','surface_metric':f"Bidirectional mean distance: {p['surface_samples']} current-area random surface samples in each direction to exact target triangles (Open3D CPU raycasting)",
              'acceleration':f'{p["surface_samples"]} fixed canonical triangle IDs and barycentric coordinates across all frames/variants; second difference normalized by same scale. Endpoints undefined; CSV also provides units per second squared.',
              'edges':'All original mesh edges; P95(abs(L_t/L_(t-1)-1)); collapsed previous edges excluded and counted explicitly.',
              'reference':'Per-frame meshes decoded from the same common backbone, NOT GT','frames':f'All {T} frames; all variants share the same full temporal context','smoothing':'None','topology_fixed':True,
              'landmark_sampling':'Euclidean FPS with at least one vertex per mesh-connected component; neighborhoods use shortest edge-graph geodesics, approximation to continuous geodesics.'}
    (OUT/'evaluation_protocol.json').write_text(json.dumps(protocol,indent=2))
    print(json.dumps(summaries,indent=2),flush=True)
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--variants', nargs='+')
    args = parser.parse_args()
    run(args.output, args.variants)
