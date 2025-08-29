

def remove_noise(pcd, method="statistical", params=None):
    """Aplica remoción de ruido: statistical o radius"""
    if method == "statistical":
        nb_neighbors = params.get("nb_neighbors", 20)
        std_ratio = params.get("std_ratio", 2.0)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors, std_ratio)
        removed = len(pcd.points) - len(ind)
        return pcd, removed
    elif method == "radius":
        nb_points = params.get("nb_points", 16)
        radius = params.get("radius", 0.05)
        pcd, ind = pcd.remove_radius_outlier(nb_points, radius)
        removed = len(pcd.points) - len(ind)
        return pcd, removed
    return pcd, 0