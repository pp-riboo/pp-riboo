"""One frame from each separately published, licensed real-camera workbench."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util

from collect import HERE,R,TEMP,read,save,sheets

spec=importlib.util.spec_from_file_location("prior_tabletop_acquisition",R/"category_v55_eval/robot_photos.py")
loader=importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)
loader.HERE=HERE
loader.STAGING=TEMP

DATASETS=[
 "RickRain/so101_test_single_lego","yippyyipyip/lego_pickplace","Allenljh/so101_lego_data",
 "hey-kido/so101_lego_dataset","cesarlopezze/so101_lego_day2","sunq/so101_lego","howld/so100_grab_lego",
 "o-hisa/pick_lego_triple_cam","tizzymouse/so101_lego_pick_place","abemi/pick_up_orange_lego",
 "stevenbobo/so100_test_lego3","funXedu/so101_lego_brick","Aayush1104/Lego_Pick_and_Place",
 "maxdoesch/lego_pick_and_place","sergiov2000/so100_lego_and_ball_40_lego",
 "eruedas/so101_3cams_pickplace-red-lego_real","maximilienroberti/so100_lego_red_box","pranavsaroha/so100_legos",
 "triton7777/so100_lego_task1","shankartr123/so101-lego-nov7-dataset","cmcgartoll/lego_pick_and_place",
 "joonsu0109/so100_pickup_green_lego","anthonyav/so100-lego","ayksr/simple-lego-pickup-v2.1",
 "m1b/koch_pick_red_lego_green_box","annarborace01/lego_brick_pick_up_dataset",
 "nuoyihan/so101-legoman","zonglin11/lerobot_bi_so100_pickup_lego","Baptiste-le-Beaudry/teleop_pick_and_place_lego_test",
 "love3165303/so100_pick_lego1"]

if __name__=="__main__":
    if (HERE/"frozen.json").exists():raise ValueError("Locked")
    records=[(800000000+i,k) for i,k in enumerate(DATASETS,1)]
    file=TEMP/"workbenches.json"
    rows=read(file) if file.exists() else []
    existing={r["id"] for r in rows}
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows.extend(r for r in pool.map(loader.safe,[t for t in records if t[0] not in existing]) if r)
    for r in rows:r["kind"]="lego"
    save(TEMP/"workbenches.json",rows)
    sheets(rows,"workbench")
