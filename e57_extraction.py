import os
import json
import numpy as np
import cv2
import pye57
import inspect


def serialize_deep_raw(
    obj,
    _depth=0,
    _max_depth=50,
    call_functions=False,
    include_private=False,
    max_array_preview=10
):
    """
    Serializa cualquier objeto en bruto, sin referencias ni $ref.
    - Expande clases dentro de clases, listas, diccionarios y numpy arrays.
    - Llama a funciones sin argumentos si `call_functions=True`.
    - Limita la profundidad para prevenir loops infinitos.
    """
    if _depth > _max_depth:
        return f"<Max depth {_max_depth} reached>"

    # -----------------
    # Tipos básicos
    # -----------------
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj

    # -----------------
    # Numpy arrays
    # -----------------
    if isinstance(obj, np.ndarray):
        if obj.size > 100000:
            return {
                "$type": "ndarray",
                "shape": obj.shape,
                "dtype": str(obj.dtype),
                "preview": obj.flatten()[:max_array_preview].tolist()
            }
        return obj.tolist()

    # -----------------
    # Listas, tuplas, sets
    # -----------------
    if isinstance(obj, (list, tuple, set)):
        return [
            serialize_deep_raw(item, _depth + 1, _max_depth,
                               call_functions, include_private, max_array_preview)
            for item in obj
        ]

    # -----------------
    # Diccionarios
    # -----------------
    if isinstance(obj, dict) or hasattr(obj, "keys"):
        try:
            return {
                str(k): serialize_deep_raw(v, _depth + 1, _max_depth, call_functions, include_private, max_array_preview)
                for k, v in dict(obj).items()
            }
        except Exception:
            return str(obj)

    # -----------------
    # Objetos con value()
    # -----------------
    if hasattr(obj, "value") and callable(obj.value):
        try:
            return serialize_deep_raw(obj.value(), _depth + 1, _max_depth, call_functions, include_private, max_array_preview)
        except Exception:
            return str(obj)

    # -----------------
    # Objetos complejos (clases con atributos)
    # -----------------
    if hasattr(obj, "__dict__") or any(not k.startswith("_") for k in dir(obj)):
        result = {}
        for attr in dir(obj):
            if not include_private and attr.startswith("_"):
                continue
            try:
                val = getattr(obj, attr)
                if callable(val):
                    if call_functions:
                        sig = inspect.signature(val)
                        if len(sig.parameters) == 0:
                            try:
                                result[attr] = serialize_deep_raw(
                                    val(),
                                    _depth + 1,
                                    _max_depth,
                                    call_functions,
                                    include_private,
                                    max_array_preview
                                )
                            except Exception as e:
                                result[attr] = f"<error calling: {e}>"
                        else:
                            result[attr] = "<function with args skipped>"
                    # si no se ejecutan, se omiten
                else:
                    result[attr] = serialize_deep_raw(
                        val,
                        _depth + 1,
                        _max_depth,
                        call_functions,
                        include_private,
                        max_array_preview
                    )
            except Exception:
                result[attr] = "<unserializable>"
        return result

    # -----------------
    # Fallback a string
    # -----------------
    return str(obj)


# ===============================
# Utilities
# ===============================
def distance(p1, p2):
    """Calculate Euclidean distance between two 3D points."""
    return np.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))


def quat_trans_to_mat4(q, t):
    """q=(x,y,z,w), t=(tx,ty,tz). Devuelve matriz 4x4 row-major."""
    x, y, z, w = q
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z

    R00 = 1 - 2*(yy + zz)
    R01 = 2*(xy - wz)
    R02 = 2*(xz + wy)

    R10 = 2*(xy + wz)
    R11 = 1 - 2*(xx + zz)
    R12 = 2*(yz - wx)

    R20 = 2*(xz - wy)
    R21 = 2*(yz + wx)
    R22 = 1 - 2*(xx + yy)

    tx, ty, tz = t
    return [
        [R00, R01, R02, tx],
        [R10, R11, R12, ty],
        [R20, R21, R22, tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def serialize_e57_node(node, max_array_preview=10):
    """
    Serialize pye57 nodes (ScanHeader, StructureNode, FloatNode, arrays) into a JSON-serializable dict.
    Safely skips attributes that are not defined in the E57 file.
    """
    result = {}
    for attr in dir(node):
        if attr.startswith("_"):
            continue
        try:
            val = getattr(node, attr)
        except (AttributeError, pye57.libe57.E57Exception):
            # Skip undefined or inaccessible attributes
            continue
        except Exception:
            result[attr] = None
            continue

        # Nodes with .value()
        if hasattr(val, "value") and callable(val.value):
            try:
                result[attr] = val.value()
            except (pye57.libe57.E57Exception, Exception):
                result[attr] = None
        # Numpy arrays
        elif isinstance(val, np.ndarray):
            if val.size > 100000:
                result[attr] = {
                    "$type": "ndarray",
                    "shape": val.shape,
                    "dtype": str(val.dtype),
                    "preview": val.flatten()[:max_array_preview].tolist()
                }
            else:
                result[attr] = val.tolist()
        # Sub-objects like StructureNode or ScanHeader
        elif hasattr(val, "__dict__") or hasattr(val, "keys"):
            subdict = {}
            for subattr in dir(val):
                if subattr.startswith("_"):
                    continue
                try:
                    subval = getattr(val, subattr)
                    if hasattr(subval, "value") and callable(subval.value):
                        subdict[subattr] = subval.value()
                    elif isinstance(subval, np.ndarray):
                        subdict[subattr] = subval.tolist()
                    else:
                        subdict[subattr] = str(subval)
                except (pye57.libe57.E57Exception, Exception):
                    subdict[subattr] = None
            result[attr] = subdict
        # Basic types
        elif isinstance(val, (int, float, str, bool, type(None))):
            result[attr] = val
        # Fallback for other types
        else:
            result[attr] = str(val)

    return result


# ===============================
# Main function
# ===============================
def extract_and_save_images_and_metadata(e57_path, output_folder):
    """
    Extracts 2D images and metadata from an E57 file and saves them to disk.

    - Extracts camera pose
    - Associates nearest sweep
    - Serializes clean JSON metadata
    """
    # Load E57
    e57 = pye57.E57(e57_path)
    root = e57.image_file.root()
    os.makedirs(output_folder, exist_ok=True)

    # ===============================
    # Read sweeps
    # ===============================
    sweeps_positions = []
    sweeps_metadata = []

    for i in range(e57.scan_count):
        header = e57.get_header(i)
        sweeps_metadata.append(header)

        # Try to get sweep position
        pos = None
        try:
            pos = (
                float(header["cartesianX"].value()),
                float(header["cartesianY"].value()),
                float(header["cartesianZ"].value())
            )
        except Exception:
            try:
                pose = header["pose"]
                pos = tuple(pose["translation"][j].value() for j in range(3))
            except Exception:
                pass
        sweeps_positions.append(pos)

    # ===============================
    # Check for images
    # ===============================
    if not root["images2D"]:
        print("The file does not contain embedded 2D images.")
        return

    # ===============================
    # Process images
    # ===============================
    for idx, img_node in enumerate(root["images2D"]):
        print(f"\nProcessing image {idx}...")
        metadata = {"index": idx}

        # -------------------
        # Representation
        # -------------------
        rep = None
        rep_type = None
        try:
            rep = img_node["pinholeRepresentation"]
            rep_type = "pinhole"
        except KeyError:
            try:
                rep = img_node["sphericalRepresentation"]
                rep_type = "spherical"
            except KeyError:
                print(
                    f"No se encontró representación válida para imagen {idx}, se omite.")
                continue
        metadata["representation_type"] = rep_type

        # -------------------
        # Save image
        # -------------------
        try:
            jpeg_node = rep["jpegImage"]
            size = jpeg_node.byteCount()
            jpeg_data = np.zeros(size, dtype=np.uint8)
            jpeg_node.read(jpeg_data, 0, size)

            image = cv2.imdecode(jpeg_data, cv2.IMREAD_COLOR)
            if image is None:
                print(f"Could not decode image {idx}")
                continue

            name = img_node.get("name").value(
            ) if "name" in img_node else f"image_{idx}"
            image_path = os.path.join(output_folder, f"{name}.jpg")
            cv2.imwrite(image_path, image)
            metadata["image_file"] = image_path

            # Nombre + dimensiones visibles en el visor
            metadata["name"] = name
            try:
                metadata["image"] = {
                    "width_px":  int(rep["imageWidth"].value()) if "imageWidth" in rep else int(image.shape[1]),
                    "height_px": int(rep["imageHeight"].value()) if "imageHeight" in rep else int(image.shape[0]),
                }
            except Exception:
                metadata["image"] = {"width_px": int(
                    image.shape[1]), "height_px": int(image.shape[0])}

        except KeyError:
            print(
                f"No jpegImage found in representation for image {idx}, skipping.")
            continue

        # -------------------
        # Camera pose  (E57_pose + pose_matrix)
        # -------------------
        img_position = None
        if img_node.get('pose'):
            pose = img_node["pose"]
            translation = tuple(pose["translation"][i].value()
                                for i in range(3))
            rotation = tuple(pose["rotation"][i].value()
                             for i in range(4))  # (x,y,z,w)
            metadata["pose"] = {
                "translation": {"x": float(translation[0]), "y": float(translation[1]), "z": float(translation[2])},
                "rotation_quaternion": {"x": float(rotation[0]), "y": float(rotation[1]), "z": float(rotation[2]), "w": float(rotation[3])},
            }
            metadata["pose_matrix"] = quat_trans_to_mat4(rotation, translation)
            img_position = translation

        # -------------------
        # Camera intrinsics (pinhole only)
        # -------------------
        if rep_type == "pinhole":
            intrinsics = {}

            def get_val(node, key):
                try:
                    return node[key].value()
                except Exception:
                    return None

            # Campos mostrados en el visor
            intrinsics["imageWidth"] = get_val(rep, "imageWidth")        # px
            intrinsics["imageHeight"] = get_val(rep, "imageHeight")       # px
            intrinsics["pixelWidth"] = get_val(rep, "pixelWidth")        # m/px
            intrinsics["pixelHeight"] = get_val(
                rep, "pixelHeight")       # m/px
            intrinsics["focalLength"] = get_val(rep, "focalLength")       # m
            intrinsics["principalPointX"] = get_val(
                rep, "principalPointX")   # px
            intrinsics["principalPointY"] = get_val(
                rep, "principalPointY")   # px

            # Matriz K (en píxeles), si es posible
            fx = (intrinsics["focalLength"] / intrinsics["pixelWidth"]
                  if intrinsics["focalLength"] and intrinsics["pixelWidth"] else None)
            fy = (intrinsics["focalLength"] / intrinsics["pixelHeight"]
                  if intrinsics["focalLength"] and intrinsics["pixelHeight"] else None)
            cx = intrinsics["principalPointX"]
            cy = intrinsics["principalPointY"]

            if fx and fy and cx is not None and cy is not None:
                intrinsics["K"] = [
                    [float(fx), 0.0,        float(cx)],
                    [0.0,       float(fy),  float(cy)],
                    [0.0,       0.0,        1.0],
                ]

            metadata["camera_intrinsics"] = intrinsics

        # -------------------
        # Nearest sweep + proxies de caja/centro
        # -------------------
        if img_position:
            distances = [distance(img_position, pos) if pos else float(
                "inf") for pos in sweeps_positions]
            closest_idx = int(np.argmin(distances))
            metadata["closest_sweep_index"] = closest_idx
            closest_sweep = serialize_deep_raw(sweeps_metadata[closest_idx])
            sweep_pos = sweeps_positions[closest_idx]
            if sweep_pos:
                closest_sweep["position"] = sweep_pos
            metadata["closest_sweep_metadata"] = closest_sweep

            # Proxy: bounds del sweep como aproximación a "Local box dimensions" y "Box center"
            try:
                cs = sweeps_metadata[closest_idx]
                if "cartesianBounds" in cs:
                    cb = cs["cartesianBounds"]
                    minX = float(cb["minX"].value()) if cb.get(
                        "minX") else None
                    maxX = float(cb["maxX"].value()) if cb.get(
                        "maxX") else None
                    minY = float(cb["minY"].value()) if cb.get(
                        "minY") else None
                    maxY = float(cb["maxY"].value()) if cb.get(
                        "maxY") else None
                    minZ = float(cb["minZ"].value()) if cb.get(
                        "minZ") else None
                    maxZ = float(cb["maxZ"].value()) if cb.get(
                        "maxZ") else None

                    if None not in (minX, maxX, minY, maxY, minZ, maxZ):
                        box_center = (
                            (minX + maxX) / 2.0,
                            (minY + maxY) / 2.0,
                            (minZ + maxZ) / 2.0,
                        )
                        local_box_dims = (
                            (maxX - minX),
                            (maxY - minY),
                            (maxZ - minZ),
                        )
                        metadata["box_center_proxy"] = {
                            "x": box_center[0], "y": box_center[1], "z": box_center[2]}
                        metadata["local_box_dimensions_proxy"] = {
                            "dx": local_box_dims[0], "dy": local_box_dims[1], "dz": local_box_dims[2]}
            except Exception:
                pass
        else:
            metadata["closest_sweep_index"] = None
            metadata["closest_sweep_metadata"] = None

        # -------------------
        # Save JSON metadata
        # -------------------
        metadata_path = os.path.join(
            output_folder, f"{metadata.get('name', f'image_{idx}')}_metadata.json")
        with open(metadata_path, "w") as f_json:
            json.dump(serialize_deep_raw(metadata), f_json, indent=4)

        print(f"Metadata saved to {metadata_path}")


# ===============================
# Main execution
# ===============================
if __name__ == "__main__":
    e57_file_path = "clouds/parking.e57"
    output_folder = "output_images"
    extract_and_save_images_and_metadata(e57_file_path, output_folder)
