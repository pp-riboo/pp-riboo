"""Local team viewer using the same photo endpoint as the Unity guide."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import sys

from fastapi import HTTPException, Response
from fastapi.responses import FileResponse
from PIL import Image

from public_render import CASES, HERE, geometry, render
sys.path.insert(0, str(HERE.parents[1] / "server"))
from app.main import app


@app.get("/", include_in_schema=False)
def viewer():
    return FileResponse(HERE / "team.html")


@app.get("/team/sample/{step}/{state}")
@lru_cache(maxsize=5)
def sample(step:int, state:str):
    if state not in CASES.get(step, ()):
        raise HTTPException(404)
    rgb,_ = render(step,state,1,59 if step==11 else 19)
    out=BytesIO()
    Image.fromarray(rgb).save(out,"JPEG",quality=91)
    return Response(out.getvalue(),media_type="image/jpeg")


@app.get("/team/repair/{model}/{motion}")
@lru_cache(maxsize=3)
def repair(model:str, motion:str):
    step=next((s for s in CASES if model==f"truck31146-repair-{s}"),None)
    if step is None or not any(m["key"]==motion for m in geometry(step)[1]):
        raise HTTPException(404)
    frames=[]
    for n in range(13):
        rgb,_=render(step,"normal",-17,38,motion=motion,lifted=1-n/12)
        frames.append(Image.fromarray(rgb))
    out=BytesIO()
    frames[0].save(out,"GIF",save_all=True,append_images=frames[1:],duration=[400]+[85]*11+[850],loop=0)
    return Response(out.getvalue(),media_type="image/gif")
