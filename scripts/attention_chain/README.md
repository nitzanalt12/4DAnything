# B · Fixed-topology mesh transfer

4DAnything's pretrained temporal decoder supplies a NodeField for every frame.
Variant A directly evaluates the field on every vertex of the anchor mesh.
Variant B takes the same field trajectories at selected control vertices.
It then fits a weighted local rigid transform for each anchor vertex using
its nearest controls along the mesh edge graph. The faces and vertex order
stay fixed. The graph and weights are built once on the anchor. Every
connected component is seeded. Rank-deficient neighborhoods fall back to
weighted translation.

`B_euclidean` keeps the same controls and evaluates the effect of using
Euclidean neighbors. `B_geo` and `B_thin` both use geodesic neighborhoods and
geodesic farthest-point sampling. The latter favors thin areas estimated by
ray intersections with opposing surfaces. Both use the original control
budget and weight bandwidth. The density sweep instead uses nested sets
of 128, 512 and 1,024 controls with density-dependent bandwidth.

## Start with a normal 4DAnything reconstruction

Follow the main project README to set up the environment and run inference.
From the repository root, set the environment and pass its `recon` directory
to the experiment. The exporter uses the saved full-context SLat and the
canonical frame recorded in `meta.json`. It uses the same 4D decoder and
runs the SAM3D mesh decoder on the anchor frame. Its dense NodeField query
adds 0.5 to the centered mesh coordinates and subtracts 0.5 from the result.
A supplies the baseline and also lets all control selections reuse the same
exact motion cache.

```bash
export PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
python -m attention_chain.mesh_b outputs/b/base \
    --recon outputs/my_clip/recon --fps 24 --euclidean
```

If you have a `mesh_transfer/sequence.npz` with `vertices_canonical`,
`vertices_object` and `faces`, use `--mesh-sequence PATH` instead of
`--recon`. For archived A/B runs, use `--anchor-mesh PATH/anchor.npz
--dense-motion PATH/A.npz --anchor FRAME`. These two reuse paths need only
NumPy and SciPy for the base comparison. Supply the actual frame rate with
`--fps`. Use `--scale` to recover a previous experiment's common object scale.

## Compare the sampling algorithms

The input directory can also be an existing A/B experiment containing
`protocol.json`, `anchor.npz`, `A.npz`, `B.npz`, `landmarks.npz`,
`node_tracks.npz` and `neighborhoods.npz`. Use new output directories.

```bash
python -m attention_chain.mesh_b_density outputs/b/base outputs/b/density
python -m attention_chain.mesh_thin_controls outputs/b/base outputs/b/thin
python -m attention_chain.mesh_intrinsic_metrics outputs/b/thin outputs/b/thin/intrinsic
python -m attention_chain.mesh_intrinsic_metrics outputs/b/density outputs/b/density/intrinsic \
    --variants A B128 B B1024
```

The density sweep needs at least 1,024 anchor vertices. Thickness estimation
uses Open3D and produces `sampling.json` and `thin_motion_metrics.json`.
Intrinsic evaluation uses Matplotlib for plots and writes per-frame and
summary CSVs with signed volume change on closed, oriented components,
adjacent-face angle changes, and temporal normal changes. Volume is
algebraic in the presence of self-intersections.

To also measure bidirectional surface distance, edge-length change, and
surface acceleration, pass `--reference-meshes PATH` to the base command and
run `python -m attention_chain.evaluate outputs/b/base`. On the GPU route
the reference directory is populated by separately decoding each frame's
SLat. On the cache routes pass an existing directory containing
`frame_0000.npz` and subsequent files with `vertices` and `faces` in the same
object coordinates. These reference meshes are model outputs. With reference
meshes in the protocol, both sampling sweeps also write their surface metric
CSVs. Use `--preview` on either sweep to render when the protocol supplies
the original layout and precomputed camera intrinsics and frames.
