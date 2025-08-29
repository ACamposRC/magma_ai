import open3d as o3d
import os, laspy
import numpy as np


def load_point_cloud(file_path: str):
    pcd = None
    ext = os.path.splitext(file_path)[1].lower()
    print(f"📂 Uploading Point Cloud File: {file_path}")
    if ext in [".ply", ".pcd", ".xyz", ".pts"]:
        print(f"📂 Loading with Open3D: {file_path}")
        pcd = o3d.io.read_point_cloud(file_path)
        

    elif ext == ".las":
        print(f"📂 Loading LAS file with laspy: {file_path}")
        las = laspy.read(file_path)
        points = np.vstack((las.x, las.y, las.z)).transpose()
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        # Opcional: agregar color si existe en el LAS
        if hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
            colors = np.vstack((las.red, las.green, las.blue)).transpose()
            colors = colors / 65535.0  # Normalizar (16-bit -> 0-1)
            pcd.colors = o3d.utility.Vector3dVector(colors)

        

    else:
        raise ValueError(f"❌ Unsupported format: {ext}")

    if not pcd:
        raise ValueError(f"❌ Point Cloud not louded")

    print(f"✅ Point Cloud With {len(pcd.points)} points")
    return pcd