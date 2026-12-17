"""Fixed-surface sampling and geodesic local rigid transfer; no learned fitting."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


def graph(vertices, faces):
    edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    length=np.maximum(np.linalg.norm(vertices[edges[:,0]]-vertices[edges[:,1]],axis=1),1e-12)
    g=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(vertices),len(vertices))).tocsr()
    n,labels=connected_components(g,directed=False)
    return g,labels,edges


def landmarks(vertices,faces,budget=512,seed=20261208,extra=()):
    g,labels,edges=graph(vertices,faces)
    # Every connected component gets a landmark, even when this exceeds the nominal budget.
    selected=list(dict.fromkeys(map(int,extra)))
    for c in range(labels.max()+1):
        ids=np.flatnonzero(labels==c)
        if not any(labels[i]==c for i in selected):selected.append(int(ids[len(ids)//2]))
    rng=np.random.default_rng(seed)
    if not selected:selected=[int(rng.integers(len(vertices)))]
    distances=np.full(len(vertices),np.inf)
    for j in selected:distances=np.minimum(distances,np.sum((vertices-vertices[j])**2,axis=1))
    while len(selected)<min(max(budget,len(selected)),len(vertices)):
        j=int(np.argmax(distances));selected.append(j)
        distances=np.minimum(distances,np.sum((vertices-vertices[j])**2,axis=1))
    selected=np.asarray(selected,np.int64)
    return g,labels,edges,selected


def extend_landmarks(vertices, original, count):
    """Continue farthest-point sampling while preserving the existing controls."""
    chosen = original.tolist()
    distances = np.full(len(vertices), np.inf, dtype=np.float32)
    for vertex in chosen:
        distances = np.minimum(distances, ((vertices-vertices[vertex])**2).sum(1))
    while len(chosen) < count:
        vertex = int(distances.argmax())
        chosen.append(vertex)
        distances = np.minimum(distances, ((vertices-vertices[vertex])**2).sum(1))
    return np.asarray(chosen)


def neighborhoods(g,vertices,ids,k=16):
    # Keep only k best graph-distance landmarks per vertex; never materialize KxV permanently.
    best=np.full((len(vertices),k),np.inf,np.float64)
    indices=np.zeros((len(vertices),k),np.int32)
    for start in range(0,len(ids),32):
        ds=dijkstra(g,directed=False,indices=ids[start:start+32]).T
        ii=np.broadcast_to(np.arange(start,min(start+32,len(ids))),(len(vertices),ds.shape[1]))
        ds=np.concatenate([best,ds],1);ii=np.concatenate([indices,ii],1)
        take=np.argpartition(ds,k-1,axis=1)[:,:k]
        best=np.take_along_axis(ds,take,1);indices=np.take_along_axis(ii,take,1)
        print('geodesic neighborhoods',start+len(ii[0])-k,'/',len(ids),flush=True)
    order=np.argsort(best,axis=1);best=np.take_along_axis(best,order,1);indices=np.take_along_axis(indices,order,1)
    # Shared spacing from landmark nearest-neighbor distances, same sigma for Euclidean control.
    at_landmarks=best[ids]
    spacing=np.where((at_landmarks>1e-12)&np.isfinite(at_landmarks),at_landmarks,np.inf).min(1)
    spacing=spacing[np.isfinite(spacing)]
    sigma=max(float(np.median(spacing)) if len(spacing) else 1e-5,1e-5)*2
    weights=np.exp(-np.minimum((best/sigma)**2,1400)/2);weights[~np.isfinite(best)]=0
    # Ensure the nearest finite landmark dominates rather than all weights underflowing.
    bad=weights.sum(1)==0
    weights[bad,0]=1
    weights/=weights.sum(1,keepdims=True)
    return indices,weights,sigma


def rigid_transfer(vertices,landmark_rest,trajectories,indices,weights,return_rotations=False):
    """Weighted Procrustes with det(R)=+1; rank<2 -> weighted translation, no cross-component fallback."""
    v=np.asarray(vertices,np.float64);p=np.asarray(landmark_rest,np.float64)
    results=[];fallback_counts=[];rotation_results=[]
    for t,target in enumerate(trajectories):
        pieces=[];fallback=0
        for start in range(0,len(v),8192):
            nb=indices[start:start+8192];w=weights[start:start+8192]
            x=p[nb];y=target[nb].astype(np.float64)
            mx=(x*w[...,None]).sum(1);my=(y*w[...,None]).sum(1)
            xc=x-mx[:,None];yc=y-my[:,None]
            cov=np.einsum('nki,nk,nkj->nij',xc,w,yc)
            u,s,vt=np.linalg.svd(cov)
            rot=np.einsum('nij,njk->nik',u,vt)
            reflection=np.linalg.det(rot)<0
            u[reflection,:,-1]*=-1
            rot=u@vt
            stable=(s[:,0]>1e-12)&(s[:,1]>s[:,0]*1e-4)&((w>1e-5).sum(1)>=3)
            rigid=np.einsum('ni,nij->nj',v[start:start+len(nb)]-mx,rot)+my
            translation=v[start:start+len(nb)]+my-mx
            pieces.append(np.where(stable[:,None],rigid,translation));fallback+=int((~stable).sum())
            if return_rotations:
                # Row-vector Procrustes rotations. Translation fallback has identity rotation.
                rot[~stable]=np.eye(3)
                rotation_results.append(rot.astype(np.float32))
        results.append(np.concatenate(pieces).astype(np.float32));fallback_counts.append(fallback)
        if t%15==0:print('rigid frame',t,'translation fallback vertices',fallback,flush=True)
    if return_rotations:
        return np.stack(results),fallback_counts,np.concatenate(rotation_results)
    return np.stack(results),fallback_counts


def surface_binding(vertices,faces,n,seed):
    rng=np.random.default_rng(seed);tri=vertices[faces]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    face_ids=rng.choice(len(faces),n,p=area/area.sum())
    u=np.sqrt(rng.random(n));v=rng.random(n)
    bary=np.stack([1-u,u*(1-v),u*v],1)
    return face_ids,bary


def bound_points(vertices,faces,face_ids,bary):
    return (vertices[faces[face_ids]]*bary[...,None]).sum(1)
