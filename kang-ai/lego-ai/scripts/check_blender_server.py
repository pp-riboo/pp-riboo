import blenderproc as bproc
import bpy
import os

print("Blender:", bpy.app.version_string)
print("CUDA_VISIBLE_DEVICES:",
      os.environ.get("CUDA_VISIBLE_DEVICES"))

assert bpy.app.version[:3] == (4, 2, 1)

prefs = bpy.context.preferences.addons["cycles"].preferences

for backend in ["OPTIX", "CUDA"]:
    print("\nBACKEND:", backend)
    try:
        prefs.compute_device_type = backend
        prefs.refresh_devices()

        for device in prefs.devices:
            print("DEVICE:", device.name,
                  "| TYPE:", device.type,
                  "| ID:", device.id)
    except Exception as e:
        print("ERROR:", e)

print("\n[BLENDER INSTALL CHECK COMPLETE]")
