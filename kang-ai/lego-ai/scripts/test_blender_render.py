import blenderproc as bproc
import bpy
import numpy as np
import cv2
import scipy
import time
from mathutils import Vector

print("NumPy:", np.__version__)
print("OpenCV:", cv2.__version__)
print("SciPy:", scipy.__version__)

bproc.init()

# 허용된 물리 GPU 1번만 활성화
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.refresh_devices()

devices = [d for d in prefs.devices if d.type == "OPTIX"]

assert len(devices) == 1
assert "0000:02:00" in devices[0].id

for d in prefs.devices:
    d.use = (d.type == "OPTIX" and "0000:02:00" in d.id)
    print(d.name, d.type, "Enabled:", d.use)

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"

# 테스트용 정육면체
bpy.ops.mesh.primitive_cube_add(size=1)
bpy.context.object["lego_index"] = 1

# 카메라 설정
location = Vector((3, -3, 2))
rotation = (-location).to_track_quat("-Z", "Y")
pose = rotation.to_matrix().to_4x4()
pose.translation = location

K = np.array([
    [563.2, 0, 255.5],
    [0, 563.2, 255.5],
    [0, 0, 1]
])

bproc.camera.set_intrinsics_from_K_matrix(K, 512, 512)
bproc.camera.add_camera_pose(np.array(pose))

# 조명
bproc.renderer.set_world_background(
    [0.5, 0.5, 0.5], strength=0.5
)

bproc.renderer.set_max_amount_of_samples(32)
bproc.renderer.enable_depth_output(
    activate_antialiasing=False
)
bproc.renderer.enable_segmentation_output(
    map_by=["lego_index"],
    default_values={"lego_index": 0}
)

start = time.perf_counter()
data = bproc.renderer.render()
elapsed = time.perf_counter() - start

for key in ["colors", "depth", "lego_index_segmaps"]:
    assert key in data, key
    print(key, np.asarray(data[key]).shape)

assert np.any(np.asarray(data["lego_index_segmaps"]) == 1)

print("Render time:", elapsed)
print("[GPU RENDER TEST PASS]")
