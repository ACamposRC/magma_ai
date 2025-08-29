
import open3d as o3d
import numpy as np

def crop_pointcloud(pcd, crop_config=None):
    """Recorta la nube con AABB u OBB"""
    if not crop_config:
        return pcd
    if "aabb" in crop_config:
        min_bound = crop_config["aabb"]["min"]
        max_bound = crop_config["aabb"]["max"]
        bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
        return pcd.crop(bbox)
    if "obb" in crop_config:
        center = crop_config["obb"]["center"]
        R = np.array(crop_config["obb"]["rotation"])
        extent = crop_config["obb"]["extent"]
        bbox = o3d.geometry.OrientedBoundingBox(center, R, extent)
        return pcd.crop(bbox)
    return pcd