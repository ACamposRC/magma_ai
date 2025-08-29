import os
import random
import time
import json
import uuid
import logging
import tempfile
import open3d as o3d
import numpy as np
import laspy
from tqdm import tqdm
from datetime import datetime
from sklearn.cluster import DBSCAN
import pye57
from segementar import semantic_segmentation_open3dml
# -------------------------------
# Logging
# -------------------------------
class TqdmLoggingHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[TqdmLoggingHandler()]
)

# -------------------------------
# Utils
# -------------------------------
def json_safe(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (set,)):
        return list(obj)
    return obj

def safe_tempfile_filename(prefix="pc_", suffix=".ply"):
    tmpdir = tempfile.gettempdir()
    return os.path.join(tmpdir, f"{prefix}{uuid.uuid4()}{suffix}")

# -------------------------------
# Load & Preprocess
# -------------------------------
def load_pointcloud(path):
    ext = os.path.splitext(path)[1].lower()
    logging.info(f"📂 Uploading point cloud: {path}")
    if ext == ".e57":
        try:
            e57 = pye57.E57(path)
            data3d = e57.read_scan(0)
            points = np.vstack((data3d['cartesianX'], data3d['cartesianY'], data3d['cartesianZ'])).T
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            if 'colorRed' in data3d and 'colorGreen' in data3d and 'colorBlue' in data3d:
                colors = np.vstack((data3d['colorRed'], data3d['colorGreen'], data3d['colorBlue'])).T / 255.0
                pcd.colors = o3d.utility.Vector3dVector(colors)
        except Exception as e:
            logging.error(f"Error loading .e57 file with pye57: {e}")
            pcd = None
    elif ext in [".ply", ".pcd", ".xyz", ".pts"]:
        pcd = o3d.io.read_point_cloud(path)
    elif ext == ".las":
        las = laspy.read(path)
        points = np.vstack((las.x, las.y, las.z)).T
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
            colors = np.vstack((las.red, las.green, las.blue)).T
            maxval = colors.max() if colors.size > 0 else 1
            if maxval > 1:
                colors = colors / float(maxval)
            pcd.colors = o3d.utility.Vector3dVector(colors)
    else:
        raise ValueError(f"❌ Unsupported format: {ext}")
    if pcd is None or len(pcd.points) == 0:
        raise ValueError(f"❌ Point Cloud not loaded or empty: {path}")
    logging.info(f"✅ Loaded {len(pcd.points)} points")
    return pcd

def voxel_downsample(pcd, voxel_size=0.05):
    return pcd.voxel_down_sample(voxel_size) if voxel_size>0 else pcd

def remove_noise(pcd, method="statistical", params=None):
    if params is None: params={}
    if method=="statistical":
        filtered,_=pcd.remove_statistical_outlier(params.get("nb_neighbors",20), params.get("std_ratio",2.0))
        return filtered
    elif method=="radius":
        filtered,_=pcd.remove_radius_outlier(params.get("nb_points",16), params.get("radius",0.05))
        return filtered
    return pcd

def crop_pointcloud(pcd, crop_config=None):
    if not crop_config: return pcd
    if "aabb" in crop_config:
        min_bound = np.array(crop_config["aabb"]["min"])
        max_bound = np.array(crop_config["aabb"]["max"])
        bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound,max_bound)
        return pcd.crop(bbox)
    if "obb" in crop_config:
        center = np.array(crop_config["obb"]["center"])
        R = np.array(crop_config["obb"]["rotation"])
        extent = np.array(crop_config["obb"]["extent"])
        bbox = o3d.geometry.OrientedBoundingBox(center,R,extent)
        return pcd.crop(bbox)
    return pcd

def estimate_normals(pcd, params=None):
    if params is None: params={}
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=params.get("radius",0.1),
        max_nn=params.get("max_nn",30)
    ))
    return pcd

def preprocess_pointcloud(path, config):
    metrics = {"file": path, "id": str(uuid.uuid4())}
    total_start = time.time()
    steps=[
        ("load", lambda _: load_pointcloud(path)),
        ("downsample", lambda p: voxel_downsample(p, config.get("voxel_size",0.05))),
        ("remove_noise", lambda p: remove_noise(p, config.get("noise_method","none"), config.get("noise_params",{}))),
        ("crop", lambda p: crop_pointcloud(p, config.get("crop_config",None))),
        ("estimate_normals", lambda p: estimate_normals(p, config.get("normals_params",{}))),
    ]
    pcd=None
    for step_name, func in tqdm(steps, desc="Preprocessing", unit="step"):
        start=time.time()
        pcd=func(None) if pcd is None else func(pcd)
        metrics[f"time_{step_name}"]=round(time.time()-start,4)
        metrics[f"points_after_{step_name}"]=len(pcd.points)
    os.makedirs("results", exist_ok=True)
    timestamp=datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file=os.path.join("results", f"preprocessed_{timestamp}.ply")
    o3d.io.write_point_cloud(out_file, pcd)
    metrics["output_file"]=out_file
    metrics["time_total_preprocess"]=round(time.time()-total_start,4)
    logging.info(f"💾 Preprocessed point cloud saved → {out_file}")
    return pcd, metrics

# -------------------------------
# Segmentación y Clasificación
# -------------------------------
def segment_and_classify(pcd, config=None):
    if config is None: config={}
    points=np.asarray(pcd.points)
    n_points=len(points)
    mask=np.ones(n_points,dtype=bool)
    segments=[]
    class_colors={
        "floor_or_ceiling":[50000,50000,50000],
        "wall":[60000,30000,30000],
        "window_or_door":[40000,40000,60000],
        "tree":[0,60000,0],
        "small_object":[60000,60000,0],
        "object_cluster":[30000,30000,30000]
    }
    colors=np.zeros((n_points,3),dtype=np.uint16)
    # Planes RANSAC
    max_planes=config.get("max_planes",5)
    plane_distance_threshold=config.get("plane_distance_threshold",0.02)
    ransac_n=config.get("ransac_n",3)
    num_iterations=config.get("num_iterations",1000)
    min_plane_points=config.get("min_plane_points",1000)
    pcd_remaining=pcd
    for i in range(max_planes):
        if np.sum(mask)<min_plane_points: break
        plane_model, inliers = pcd_remaining.segment_plane(
            distance_threshold=plane_distance_threshold,
            ransac_n=ransac_n,
            num_iterations=num_iterations
        )
        if len(inliers)<min_plane_points: break
        global_idx=np.where(mask)[0][inliers]
        segments.append({
            "type":"plane",
            "plane_index":i,
            "model":plane_model,
            "normal":(np.array(plane_model[:3])/np.linalg.norm(plane_model[:3])).tolist(),
            "n_points":len(inliers),
            "indices":global_idx.tolist()
        })
        mask[global_idx]=False
        colors[global_idx]=class_colors["floor_or_ceiling"]
        pcd_remaining=pcd.select_by_index(np.where(mask)[0])
    # Clusters DBSCAN
    remaining_points=points[mask]
    if len(remaining_points)>0:
        eps=config.get("dbscan_eps",0.05)
        min_pts=config.get("dbscan_min_points",30)
        db=DBSCAN(eps=eps,min_samples=min_pts,n_jobs=-1).fit(remaining_points)
        labels=db.labels_
        for lbl in set(labels):
            if lbl==-1: continue
            idx=np.where(labels==lbl)[0]
            global_idx=np.where(mask)[0][idx]
            segments.append({
                "type":"cluster",
                "cluster_id":int(lbl),
                "n_points":len(idx),
                "indices":global_idx.tolist()
            })
            mask[global_idx]=False
            colors[global_idx]=class_colors["object_cluster"]
    # Clasificación semántica
    min_tree_height=config.get("min_tree_height",1.5)
    max_object_points=config.get("max_object_points",5000)
    classified_segments=[]
    for s in segments:
        cls="unknown"
        if s["type"]=="plane":
            nx,ny,nz=s["normal"]
            if abs(nz)>0.85: cls="floor_or_ceiling"
            elif abs(nz)>0.4: cls="wall"
            if cls=="wall" and s["n_points"]<max_object_points: cls="window_or_door"
        else:
            cluster_points=points[s["indices"]]
            height=cluster_points[:,2].max()-cluster_points[:,2].min()
            if height>min_tree_height: cls="tree"
            elif s["n_points"]<max_object_points: cls="small_object"
            else: cls="object_cluster"
        s["class"]=cls
        classified_segments.append(s)
        if cls in class_colors: colors[s["indices"]]=class_colors[cls]
    # Guardar LAS coloreado
    os.makedirs("results", exist_ok=True)
    timestamp=datetime.now().strftime("%Y%m%d_%H%M%S")
    las_file_path=os.path.join("results", f"segmented_point_cloud_{timestamp}.las")
    try:
        header=laspy.LasHeader(point_format=3,version="1.2")
        las=laspy.LasData(header)
        las.x=points[:,0]
        las.y=points[:,1]
        las.z=points[:,2]
        las.red=colors[:,0]
        las.green=colors[:,1]
        las.blue=colors[:,2]
        las.write(las_file_path)
        logging.info(f"💾 Segmented point cloud saved → {las_file_path}")
    except Exception as e:
        logging.error(f"❌ Error saving LAS: {e}")
    metrics={
        "segments_found":len(classified_segments),
        "planes_extracted":sum(1 for s in classified_segments if s["type"]=="plane"),
        "clusters_found":sum(1 for s in classified_segments if s["type"]=="cluster"),
        "segmented_las_file":las_file_path
    }
    return classified_segments, metrics

# -------------------------------
# Export IFC (Placeholder)
# -------------------------------
def export_to_ifc(classified_segments, out_path=None):
    if out_path is None:
        out_path=os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}_mapped.ifc.json")
    summary={"ifc_mapped":True, "n_entities":len(classified_segments)}
    with open(out_path,"w") as fh:
        json.dump({"segments":classified_segments,"summary":summary},fh,indent=2,default=json_safe,ensure_ascii=False)
    logging.info(f"🏗️  IFC export saved → {out_path}")
    return out_path

# -------------------------------
# Pipeline completo
# -------------------------------
def run_pipeline(files, CONFIG):
    report={"pipeline_status":"IN_PROGRESS","started_at":datetime.now().isoformat(),"files":[]}
    for f in tqdm(files, desc="Files", unit="file"):
        file_report={"file":f,"status":"ok","steps":[]}
        try:
            # Preprocesamiento
            start=time.time()
            pcd, metrics_pre=preprocess_pointcloud(f, CONFIG)
            file_report["steps"].append({"step":"Preprocessing","status":"SUCCESS","duration_seconds":round(time.time()-start,2),"details":metrics_pre})
            # Segmentación y Clasificación
      
   
            labels, seg_out_file = semantic_segmentation_open3dml(pcd, dataset_type=CONFIG['model'])
            file_report["steps"].append({
                "step": "Semantic Segmentation (Open3D-ML)",
                "status": "SUCCESS",
                "duration_seconds": round(time.time()-start, 2),
                "details": {
                    "segmented_ply": seg_out_file,
                    "unique_labels": np.unique(labels).tolist()
                }
            })
    
        except Exception as e:
            logging.exception(f"Error processing {f}: {e}")
            file_report["status"]="error"
            file_report["error"]=str(e)
        report["files"].append(file_report)
    report["pipeline_status"]="SUCCESS" if all(f["status"]=="ok" for f in report["files"]) else "FAILED"
    report["finished_at"]=datetime.now().isoformat()
    report["n_files"]=len(report["files"])
    os.makedirs("reports", exist_ok=True)
    report_file=os.path.join("reports",f"pipeline_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(report_file,"w",encoding="utf-8") as fh:
        json.dump(report,fh,indent=4,ensure_ascii=False,default=json_safe)
    logging.info(f"📊 Report generated → {report_file}")
    return report_file, report

# -------------------------------
# Main
# -------------------------------
if __name__=="__main__":
    CONFIG={
        "voxel_size":0.02,
        "noise_method":"statistical",
        "noise_params":{"nb_neighbors":20,"std_ratio":2.0},
        "crop_config":None,
        "normals_params":{"radius":0.1,"max_nn":30},
        "model":"semantic3d",
        "segment":{
            "max_planes":6,
            "plane_distance_threshold":0.03,
            "ransac_n":3,
            "num_iterations":1000,
            "min_plane_points":2000,
            "dbscan_eps":0.05,
            "dbscan_min_points":30,
            "min_tree_height":1.5,
            "max_object_points":5000
        },
        "ifc_out":None
    }

    FILES=[
        r"clouds/ITC_BUILDING.las"
    ]

    report_file, all_metrics=run_pipeline(FILES, CONFIG)
    logging.info(f"🎉 Pipeline finished. Report: {report_file}")
