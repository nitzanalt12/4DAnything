"""Render the actual untextured mesh from the input and a fixed camera."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

from anything4d.render.gaussians import intrinsics, layout_matrix, look_at
from anything4d.render.videos import writer


WIDTH, HEIGHT = 480, 270


def rays(A, b, scale, K):
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    directions = np.stack(((x + .5 - K[0, 2])/K[0, 0], (y + .5 - K[1, 2])/K[1, 1],
                           np.ones_like(x)), axis=-1) @ A
    eye = -b @ A / scale
    return o3d.core.Tensor(np.concatenate((np.broadcast_to(eye, directions.shape), directions),
                                          axis=-1).astype(np.float32))


def mesh_panel(scene, camera, rotation, title):
    hit = scene.cast_rays(camera, nthreads=6)
    foreground = np.isfinite(hit['t_hit'].numpy())
    normals = hit['primitive_normals'].numpy()[foreground] @ rotation.T
    shade = .28 + .72*np.abs(normals @ np.array([-.32, -.46, -.83])).clip(0, 1)
    rgb = np.full((HEIGHT, WIDTH, 3), (238, 242, 245), np.uint8)
    rgb[foreground] = (shade[:, None]*[99, 168, 210]).astype(np.uint8)
    return label(Image.fromarray(rgb), title)


def label(image, title):
    drawing = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    drawing.rectangle((0, 0, WIDTH, 23), fill=(22, 32, 39))
    drawing.text((8, 3), title, fill='white', font=font)
    return np.asarray(image)


def scene(vertices, faces):
    renderer = o3d.t.geometry.RaycastingScene(nthreads=6)
    renderer.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), faces)
    return renderer


def render(source, output, anchor_only, preview_frame=None, variants=None):
    p = json.loads((source/'protocol.json').read_text())
    poses = json.loads(Path(p['layout']).read_text())['layout']
    pre = Path(p['precompute'])
    with np.load(pre/'cameras.npz') as data:
        calibration = data['intrinsics'].copy()
        width, height = data['image_size']
    calibration[:, 0] *= WIDTH/width
    calibration[:, 1] *= HEIGHT/height
    with np.load(source/'anchor.npz') as data:
        rest, triangles = data['vertices'], data['faces']
    faces = o3d.core.Tensor(triangles.astype(np.uint32))
    anchor = p['anchor']
    view, _, _ = layout_matrix(poses[0])
    up = view.T @ [0., -1., 0.]
    forward = view.T @ [0., 0., 1.]
    lo, hi = np.percentile(rest, [0.15, 99.85], axis=0)
    center = (lo+hi)/2
    radius = np.linalg.norm(hi-lo)/2
    fixed = look_at(center - 5.0*radius*forward + .15*radius*up, center, up)
    rot = fixed[:3, :3]
    fixed_rays = rays(rot, fixed[:3, 3], 1, intrinsics(WIDTH, HEIGHT))
    output.mkdir(parents=True, exist_ok=True)

    def input_panel(frame):
        with Image.open(pre/'frames'/f'{frame:04d}.png') as original:
            img = original.convert('RGB').resize((WIDTH, HEIGHT))
        return label(img, f'Input video  |  Frame {frame:03d}')

    A, b, scale = layout_matrix(poses[anchor])
    base = scene(rest, faces)
    anchor_image = np.concatenate((input_panel(anchor),
                                   mesh_panel(base, rays(A, b, scale, calibration[anchor]), A, 'Anchor mesh | camera'),
                                   mesh_panel(base, fixed_rays, rot, 'Anchor mesh | fixed view')), axis=1)
    Image.fromarray(anchor_image).save(output/'anchor_mesh.png')
    if anchor_only:
        return

    variants = tuple(variants) if variants is not None else ('A', 'B', 'B_geo', 'B_thin')
    if len(variants) != 4:
        raise ValueError('The comparison grid requires four mesh variants')
    meshes = {}
    for name in variants:
        with np.load(output/f'{name}.npz') as data:
            meshes[name] = data['vertices']
            if not np.array_equal(data['faces'], triangles):
                raise ValueError(f'Unexpected topology for {name}')
    if preview_frame is not None and not 0 <= preview_frame < len(poses):
        raise ValueError('Preview frame is outside the clip')
    temp = output/'mesh_comparison.tmp.mp4'
    movie = writer(str(temp), 3*WIDTH, 2*HEIGHT, p['fps']) if preview_frame is None else None
    frames = range(len(poses)) if preview_frame is None else (preview_frame,)
    try:
        for t in frames:
            pose = poses[t]
            A, b, s = layout_matrix(pose)
            camera = rays(A, b, s, calibration[t])
            tiles = [input_panel(t)]
            for name in variants:
                render_mesh = scene(meshes[name][t], faces)
                tiles.append(mesh_panel(render_mesh, camera, A, f'{name} | original camera'))
            tiles.append(mesh_panel(render_mesh, fixed_rays, rot, f'{variants[-1]} | fixed view'))
            rgb = np.concatenate((np.concatenate(tiles[:3], axis=1),
                                  np.concatenate(tiles[3:], axis=1)), axis=0)
            if movie is not None:
                movie.send(np.ascontiguousarray(rgb))
            if preview_frame is not None or t in (0, anchor, p['frames']//2, p['frames']-1):
                Image.fromarray(rgb).save(output/f'mesh_frame_{t:04d}.png')
            if t % 25 == 0:
                print(f'{p["sequence"]} mesh {t+1}/{p["frames"]}', flush=True)
    finally:
        if movie is not None:
            movie.close()
    if movie is not None:
        temp.replace(output/'mesh_comparison.mp4')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--anchor-only', action='store_true')
    parser.add_argument('--frame', type=int)
    parser.add_argument('--variants', nargs=4)
    args = parser.parse_args()
    render(args.source, args.output, args.anchor_only, args.frame, args.variants)
