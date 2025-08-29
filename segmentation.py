import logging
import open3d.ml as _ml3d
import open3d.ml.torch as ml3d
import time


SEMANTIC3D_COLORS = {
    0: [255, 192, 203],  # man-made terrain (pink)
    1: [0, 255, 0],      # natural terrain (green)
    2: [0, 255, 255],    # high vegetation (cyan)
    3: [255, 255, 0],    # low vegetation (yellow)
    4: [255, 0, 0],      # buildings (red)
    5: [190, 153, 153],  # hard scape (brown)
    6: [0, 0, 255],      # scanning artefacts (blue)
    7: [255, 255, 255],  # cars (white)
}

S3DIS_COLORS = {
    0: [233, 229, 107],  # ceiling
    1: [95, 156, 196],   # floor
    2: [80, 123, 223],   # wall
    3: [90, 187, 123],   # beam
    4: [241, 135, 100],  # column
    5: [251, 200, 80],   # window
    6: [255, 193, 203],  # door
    7: [212, 175, 55],   # table
    8: [230, 120, 175],  # chair
    9: [0, 155, 122],    # sofa
    10: [246, 118, 142], # bookcase
    11: [236, 236, 236], # board
    12: [192, 192, 192], # clutter
}

def get_model_and_colors(dataset_type):
    if dataset_type == "semantic3d":
        model_config = "models/randlanet_semantic3d.yml"
        model_weights = "models/randlanet_semantic3d_202201071330utc.pth"
        class_colors = SEMANTIC3D_COLORS
    elif dataset_type == "s3dis":
        model_config = "models/randlanet_s3dis.yml"
        model_weights = "models/randlanet_s3dis_202201071330utc.pth"
        class_colors = S3DIS_COLORS
    else:
        raise ValueError(f"Dataset no soportado: {dataset_type}")
    return model_config, model_weights, class_colors

def semantic_segmentation_open3dml(pcd, dataset_type="semantic3d", out_dir="results"):
    """
    Ejecuta segmentación semántica con Open3D-ML en una PointCloud ya cargada.

    Args:
        pcd (o3d.geometry.PointCloud): nube de puntos con o sin colores.
        dataset_type (str): "semantic3d" o "s3dis".
        out_dir (str): directorio donde guardar resultados.

    Returns:
        labels (np.ndarray): etiquetas predichas por punto.
        out_path (str): ruta al archivo PLY coloreado guardado.
    """
    import os
    import numpy as np
    import open3d.ml as _ml3d
    import open3d.ml.torch as ml3d
    import open3d as o3d

    model_config, model_weights, class_colors = get_model_and_colors(dataset_type)

    points = np.asarray(pcd.points).astype(np.float32)
    if len(pcd.colors) > 0:
        features = np.asarray(pcd.colors).astype(np.float32)
    else:
        features = np.zeros_like(points)

    # Load config and model
    cfg = _ml3d.utils.Config.load_from_file(model_config)
    model = ml3d.models.RandLANet(**cfg.model)
    pipeline = ml3d.pipelines.SemanticSegmentation(model, device="cpu", **cfg.pipeline)
    pipeline.load_ckpt(model_weights)


    data = {"point": points, "feat": features, "label": np.zeros(points.shape[0], dtype=np.int32)}
    def fix_scalars_to_arrays(d):
        for k, v in d.items():
            if isinstance(v, (np.float32, np.float64, float, int)):
                d[k] = np.array([v])
            elif isinstance(v, dict):
                fix_scalars_to_arrays(v)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        fix_scalars_to_arrays(item)

    fix_scalars_to_arrays(data)
    result = pipeline.run_inference(data)
    labels = result["predict_labels"]

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"segmented_open3dml_{dataset_type}_{int(time.time())}.ply")

    pcd_out = o3d.geometry.PointCloud()
    pcd_out.points = o3d.utility.Vector3dVector(points)
    colors = np.array([class_colors.get(int(lbl), [128,128,128]) for lbl in labels], dtype=np.float32) / 255.0
    pcd_out.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(out_path, pcd_out)

    logging.info(f"💾 Saved semantic segmentation result → {out_path}")
    return labels, out_path
