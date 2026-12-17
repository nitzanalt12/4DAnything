"""Decode the anchor mesh and query the pretrained NodeField in object space."""

import json

import numpy as np
import torch

def deform_object_points(points, field, aabb, chunk_size=32768):
    """SAM centered object points -> raw voxel frame -> exact NodeField -> centered object."""
    if points.ndim != 2 or points.shape[1] != 3 or not torch.isfinite(points).all():
        raise ValueError('Expected finite Nx3 object-space points')
    raw = (points - aabb[:3]) / aabb[3:]
    out = [field.forward(part)[0] for part in raw.split(chunk_size)]
    return torch.cat(out) * aabb[3:] + aabb[:3]


def decode_reference_mesh(coords, feats, canonical_frame, workspace):
    """Use the identical SAM3D mesh decoder/weights used by InferencePipeline.decode_slat."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp
    stem = Path(workspace) / 'slat_decoder_mesh'
    config = OmegaConf.load(str(stem) + '.yaml')
    config.pop('pretrained_ckpt_path', None)
    decoder = instantiate(config).cuda().eval()
    decoder.load_state_dict(torch.load(str(stem) + '.ckpt', map_location='cpu', weights_only=True), strict=True)
    selected = coords[:, 0] == canonical_frame
    c = coords[selected].copy()
    c[:, 0] = 0
    latent = sp.SparseTensor(coords=torch.as_tensor(c, device='cuda', dtype=torch.int32),
                             feats=torch.as_tensor(feats[selected], device='cuda', dtype=torch.float32))
    with torch.no_grad():
        mesh = decoder(latent)[0]
    if not mesh.success:
        raise RuntimeError('SAM3D returned an empty reference mesh')
    vertices, faces = mesh.vertices.detach().float(), mesh.faces.detach().long()
    del decoder, mesh, latent
    torch.cuda.empty_cache()
    return vertices, faces


def read_reconstruction(recon, workspace, checkpoint, anchor, reference_meshes):
    from anything4d.pipeline.reconstruct import run_decoder

    metadata = json.loads((recon / 'meta.json').read_text())
    anchor = int(metadata.get('canonical_frame', anchor))
    with np.load(recon / 'slat.npz') as saved:
        coords, feats = saved['coords'], saved['feats']
        frames = int(saved['num_frames'])
    if frames != int(metadata['num_frames']) or not 0 <= anchor < frames:
        raise ValueError('Saved SLat and reconstruction metadata disagree')
    model, canonical, gaussians, fields = run_decoder(
        coords, feats, frames, str(workspace), str(checkpoint), anchor)
    aabb = canonical.aabb
    if not torch.allclose(aabb, aabb.new_tensor([-.5, -.5, -.5, 1., 1., 1.])):
        raise ValueError('Unexpected NodeField coordinate bounds')
    del model, canonical, gaussians
    torch.cuda.empty_cache()
    vertices, faces = decode_reference_mesh(coords, feats, anchor, workspace)
    with torch.no_grad():
        dense = np.stack([deform_object_points(vertices, field, aabb).cpu().numpy()
                          for field in fields])
    rest, triangles = vertices.cpu().numpy(), faces.cpu().numpy()
    del fields, vertices, faces
    if reference_meshes is not None:
        reference_meshes.mkdir(parents=True, exist_ok=True)
        for frame in range(frames):
            vertices, faces = decode_reference_mesh(coords, feats, frame, workspace)
            np.savez_compressed(reference_meshes / f'frame_{frame:04d}.npz',
                                vertices=vertices.cpu().numpy(), faces=faces.cpu().numpy())
    return rest, triangles, dense, anchor
