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


def _quat_to_R3x3(w, x, y, z):
    # normaliza por seguridad
    n = (w*w + x*x + y*y + z*z) ** 0.5
    if n == 0:
        return [[1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0]]
    w, x, y, z = w/n, x/n, y/n, z/n
    r11 = 1 - 2*(y*y + z*z)
    r12 = 2*(x*y - z*w)
    r13 = 2*(x*z + y*w)
    r21 = 2*(x*y + z*w)
    r22 = 1 - 2*(x*x + z*z)
    r23 = 2*(y*z - x*w)
    r31 = 2*(x*z - y*w)
    r32 = 2*(y*z + x*w)
    r33 = 1 - 2*(x*x + y*y)
    return [[r11, r12, r13],
            [r21, r22, r23],
            [r31, r32, r33]]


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

# === pose ===


def _safe_val(node, key, default=None):
    try:
        return float(node[key].value())
    except Exception:
        return default


def read_pose_from_image_node(img_node):
    """
    Devuelve dict con las 7 propiedades:
    {
      "translation.x", "translation.y", "translation.z",
      "rotation.w", "rotation.x", "rotation.y", "rotation.z"
    }
    o None si no hay pose.
    """
    try:
        pose = img_node["pose"]
    except Exception:
        return None

    try:
        t = pose["translation"]
        r = pose["rotation"]
    except Exception:
        return None

    # NOTA: en E57 el cuaternión está documentado como (w, x, y, z).
    # Leemos por CLAVE (no por índice) para evitar desorden.
    tx = _safe_val(t, "x")
    ty = _safe_val(t, "y")
    tz = _safe_val(t, "z")

    rw = _safe_val(r, "w")
    rx = _safe_val(r, "x")
    ry = _safe_val(r, "y")
    rz = _safe_val(r, "z")

    # Si falta algo crítico, devolvemos None
    if tx is None or ty is None or tz is None or rw is None or rx is None or ry is None or rz is None:
        return None

    return {
        "translation.x": tx,
        "translation.y": ty,
        "translation.z": tz,
        "rotation.w": rw,
        "rotation.x": rx,
        "rotation.y": ry,
        "rotation.z": rz,
    }

# ===============================
# Main function
# ===============================


def extract_and_save_images_and_metadata(e57_path, output_folder):
    """
    Extracts 2D images and metadata from an E57 file and saves them to disk.

    - Extracts camera pose (position/orientation)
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
        except KeyError:
            print(
                f"No jpegImage found in representation for image {idx}, skipping.")
            continue

        # -------------------
        # Camera pose (solo 7 propiedades)
        # -------------------
        img_position = None
        if img_node.get('pose'):
            pose = img_node["pose"]

            tx = pose["translation"]["x"].value()
            ty = pose["translation"]["y"].value()
            tz = pose["translation"]["z"].value()

            rw = pose["rotation"]["w"].value()
            rx = pose["rotation"]["x"].value()
            ry = pose["rotation"]["y"].value()
            rz = pose["rotation"]["z"].value()

            metadata["position_orientation"] = {
                "translation.x": tx,
                "translation.y": ty,
                "translation.z": tz,
                "rotation.w": rw,
                "rotation.x": rx,
                "rotation.y": ry,
                "rotation.z": rz,
            }
            img_position = (tx, ty, tz)

            R = _quat_to_R3x3(rw, rx, ry, rz)
            E57_pose = [
                [R[0][0], R[0][1], R[0][2], tx],
                [R[1][0], R[1][1], R[1][2], ty],
                [R[2][0], R[2][1], R[2][2], tz],
                [0.0,      0.0,      0.0,    1.0],
            ]
            # si prefieres el formato "aplanado" (16 valores) como en algunas UI:
            E57_pose_flat = [v for row in E57_pose for v in row]

            metadata["E57_pose"] = E57_pose           # matriz 4x4
        # -------------------
        # Camera intrinsics (pinhole only)
        # -------------------
        print(rep_type)
        if rep_type == "pinhole":
            intrinsics = {}

            def get_val(node, key):
                try:
                    return node[key].value()
                except Exception:
                    return None

            intrinsics["focalLength_m"] = get_val(rep, "focalLength")
            intrinsics["pixelWidth_m"] = get_val(rep, "pixelWidth")
            intrinsics["pixelHeight_m"] = get_val(rep, "pixelHeight")
            intrinsics["principalPointX"] = get_val(rep, "principalPointX")
            intrinsics["principalPointY"] = get_val(rep, "principalPointY")
            intrinsics["imageWidth_px"] = get_val(rep, "imageWidth")
            intrinsics["imageHeight_px"] = get_val(rep, "imageHeight")

            fx = (intrinsics["focalLength_m"] / intrinsics["pixelWidth_m"]
                  if intrinsics["focalLength_m"] and intrinsics["pixelWidth_m"] else None)
            fy = (intrinsics["focalLength_m"] / intrinsics["pixelHeight_m"]
                  if intrinsics["focalLength_m"] and intrinsics["pixelHeight_m"] else None)

            if (fx and fy and
                intrinsics["principalPointX"] is not None and
                    intrinsics["principalPointY"] is not None):
                intrinsics["K"] = [
                    [float(fx), 0.0, float(intrinsics["principalPointX"])],
                    [0.0, float(fy), float(intrinsics["principalPointY"])],
                    [0.0, 0.0, 1.0],
                ]

            metadata["camera_intrinsics"] = intrinsics

        # -------------------
        # Nearest sweep
        # -------------------
        if img_position:
            distances = [distance(img_position, pos) if pos else float(
                "inf") for pos in sweeps_positions]
            closest_idx = int(np.argmin(distances))
            metadata["closest_sweep_index"] = closest_idx
            print(dir(sweeps_metadata[closest_idx]))
            closest_sweep = serialize_deep_raw(sweeps_metadata[closest_idx])
            sweep_pos = sweeps_positions[closest_idx]
            print(sweep_pos)
            if sweep_pos:
                print('cd')
                closest_sweep["position"] = sweep_pos
            metadata["closest_sweep_metadata"] = closest_sweep
            metadata["closest_sweep_metadata"]["position"] = sweep_pos
        else:
            metadata["closest_sweep_index"] = None
            metadata["closest_sweep_metadata"] = None

        if "name" in img_node:
            try:
                metadata["name"] = img_node["name"].value()
            except Exception:
                metadata["name"] = f"image_{idx}"
        else:
            metadata["name"] = f"image_{idx}"

        # -------------------
        # Save JSON metadata
        # -------------------
        metadata_path = os.path.join(output_folder, f"{name}_metadata.json")
        with open(metadata_path, "w") as f_json:
            json.dump(serialize_deep_raw(metadata), f_json, indent=4)

        print(f"Metadata saved to {metadata_path}")


# ===============================
# Main execution
# ===============================
if __name__ == "__main__":
    e57_file_path = "clouds/cloud.e57"
    output_folder = "output_images"
    extract_and_save_images_and_metadata(e57_file_path, output_folder)
