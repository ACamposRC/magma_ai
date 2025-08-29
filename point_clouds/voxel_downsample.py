


def voxel_downsample(pcd):
    """
    Reduce la densidad de la nube con voxel downsampling.
    """
    voxel_size = 0.03  # tamaño de voxel en metros (ajustar según resolución)
    print(f"🔹 Aplicando voxel downsampling con voxel_size={voxel_size}")
    down_pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    print(f"➡️ Puntos después de downsampling: {len(down_pcd.points)}")
    return down_pcd

