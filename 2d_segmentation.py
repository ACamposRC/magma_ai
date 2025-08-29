import numpy as np
import cv2
import pye57
import laspy
import torch
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# ------------------------------------------------------
def load_e57_scans(e57_path):
    e57 = pye57.E57(e57_path)
    scans_points = []
    scans_colors = []
    for scan_idx in range(e57.scan_count):
        data = e57.read_scan(scan_idx, colors=True)
        points = np.vstack((data["cartesianX"], data["cartesianY"], data["cartesianZ"])).T
        colors = None
        if "colorRed" in data and "colorGreen" in data and "colorBlue" in data:
            colors = np.vstack((data["colorRed"], data["colorGreen"], data["colorBlue"])).T
            colors = (colors / 65535 * 255).astype(np.uint8)
        scans_points.append(points)
        scans_colors.append(colors)
    return scans_points, scans_colors

# ------------------------------------------------------
def generate_spherical_image(center, points, colors, resolution_y=512):
    translated_points = points - center

    r = np.linalg.norm(translated_points, axis=1) + 1e-8
    theta = np.arctan2(translated_points[:,1], translated_points[:,0])
    phi = np.arccos(np.clip(translated_points[:,2] / r, -1.0, 1.0))

    resolution_x = resolution_y * 2
    x = ((theta + np.pi) / (2 * np.pi) * resolution_x).astype(np.int32)
    y = (phi / np.pi * resolution_y).astype(np.int32)

    image = np.zeros((resolution_y, resolution_x, 3), dtype=np.uint8)
    mapping = -np.ones((resolution_y, resolution_x), dtype=int)

    for i in range(points.shape[0]):
        ix = np.clip(x[i], 0, resolution_x-1)
        iy = np.clip(y[i], 0, resolution_y-1)
        if mapping[iy, ix] == -1 or r[i] < r[mapping[iy, ix]]:
            mapping[iy, ix] = i
            if colors is not None:
                image[iy, ix] = colors[i]
            else:
                depth_norm = 255 * (1 - (r[i] - r.min())/(r.max()-r.min()+1e-8))
                image[iy, ix] = np.array([depth_norm]*3, dtype=np.uint8)
    return image, mapping

# ------------------------------------------------------
def segment_with_sam(image, sam_checkpoint_path, device='cuda'):
    sam = sam_model_registry["vit_h"](checkpoint=sam_checkpoint_path)
    sam.to(device=device)
    mask_generator = SamAutomaticMaskGenerator(sam)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    masks = mask_generator.generate(rgb_image)
    return masks

# ------------------------------------------------------
def map_masks_to_points(masks, mapping, point_labels):
    # point_labels es un array global que almacenará la máscara asignada a cada punto en toda la nube (inicializado con -1)
    for mask_id, mask in enumerate(masks):
        seg = mask["segmentation"]
        ys, xs = np.where(seg)
        for y, x in zip(ys, xs):
            pt_idx = mapping[y, x]
            if pt_idx != -1 and point_labels[pt_idx] == -1:  # Solo asignar si no tiene etiqueta aún
                point_labels[pt_idx] = mask_id
    return point_labels

# ------------------------------------------------------
def export_segmented_las(path_out, points, colors, labels):
    header = laspy.LasHeader(point_format=3, version="1.2")
    las_out = laspy.LasData(header)

    las_out.x = points[:, 0]
    las_out.y = points[:, 1]
    las_out.z = points[:, 2]

    # Generar colores basados en etiquetas para visualización
    import matplotlib.pyplot as plt
    max_label = labels.max() if labels.size > 0 else 0
    cmap = plt.get_cmap("tab20")
    label_colors = (cmap(labels / (max_label if max_label > 0 else 1))[:, :3] * 65535).astype(np.uint16)
    label_colors[labels == -1] = np.array([65535, 65535, 65535], dtype=np.uint16)

    las_out.red = label_colors[:, 0]
    las_out.green = label_colors[:, 1]
    las_out.blue = label_colors[:, 2]

    las_out.write(path_out)
    print(f"Archivo exportado en: {path_out}")

# ------------------------------------------------------
def main():
    e57_path = "clouds/cloud.e57"
    sam_checkpoint = "models/sam_vit_h_4b8939.pth"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("Cargando scans de E57...")
    scans_points, scans_colors = load_e57_scans(e57_path)

    # Concatenar todos los puntos y colores para crear la nube completa
    all_points = np.vstack(scans_points)
    all_colors = None
    if scans_colors[0] is not None:
        all_colors = np.vstack(scans_colors)
    
    # Inicializar etiquetas globales para toda la nube: -1 = no segmentado
    point_labels = -np.ones(all_points.shape[0], dtype=int)

    start_idx = 0
    for i, (scan_pts, scan_cols) in enumerate(zip(scans_points, scans_colors)):
        print(f"Procesando scan {i+1} / {len(scans_points)}...")
        center = np.mean(scan_pts, axis=0)

        image, mapping = generate_spherical_image(center, all_points, all_colors, resolution_y=512)

        masks = segment_with_sam(image, sam_checkpoint, device=device)

        point_labels = map_masks_to_points(masks, mapping, point_labels)

        start_idx += scan_pts.shape[0]

    export_segmented_las("segmentado_por_scans.las", all_points, all_colors, point_labels)

if __name__ == "__main__":
    main()
