import open3d as o3d


def estimate_normals(pcd, params=None):
    """Estima normales de la nube de puntos"""
    radius = params.get("radius", 0.1)
    max_nn = params.get("max_nn", 30)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    return pcd