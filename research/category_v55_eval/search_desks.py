"""Discover desk and scale photographs outside the Lego category galleries."""
import json
import re
from urllib import parse
from collect import STAGING, previous, normalized, read, save
from acquire import fetch, strip, get_photo
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw

QUERIES = ['"lego" desk', '"lego" "on my"', '"Lego" "for scale"', '"lego" keyboard',
           '"lego" workbench', '"lego" laptop', '"Lego" desktop', '"lego" "on the table"']


def search(query):
    params = dict(action="query", format="json", generator="search", gsrnamespace=6,
                  gsrsearch=query, gsrlimit=30, prop="imageinfo", iiprop="url|sha1|extmetadata|mime",
                  iiextmetadatafilter="Artist|LicenseUrl|LicenseShortName|Attribution|Credit", iiurlwidth=500)
    try:
        result = json.loads(fetch("https://commons.wikimedia.org/w/api.php?" + parse.urlencode(params), 3000000))
    except OSError:
        return []
    ids, hashes, authors = previous()
    rows = []
    for page in result.get("query", {}).get("pages", {}).values():
        info = page.get("imageinfo", [{}])[0]
        if info.get("mime") != "image/jpeg":
            continue
        def field(key):
            return strip(info["extmetadata"].get(key, {}).get("value", ""))
        license_name = field("LicenseShortName")
        artist = field("Attribution") or field("Artist")
        if not re.fullmatch(r"CC (?:BY(?:-SA)? [1-4]\.0|0)|CC0|Public domain", license_name, re.I):
            continue
        if not artist or len(artist) > 230 or normalized(artist) in authors or str(page["pageid"]) in ids or info["sha1"] in hashes:
            continue
        license_url = field("LicenseUrl") or ("https://creativecommons.org/publicdomain/mark/1.0/" if license_name == "Public domain" else "")
        if license_url:
            rows.append(dict(id=page["pageid"], title=page["title"][5:], artist=artist, credit=field("Credit")[:250],
                source=info["descriptionurl"], license=license_name, license_url=license_url, category="search " + query,
                label="lego", original_sha1=info["sha1"], original=info["url"], thumb=info.get("thumburl", "")))
    return rows


def main():
    if (STAGING.parent / "frozen.json").exists():
        raise ValueError("Already frozen")
    pool = {r["id"]:r for r in read(STAGING / "catalog.json")}
    with ThreadPoolExecutor(max_workers=2) as executor:
        for rows in executor.map(search, QUERIES):
            for row in rows:
                pool.setdefault(row["id"], row)
    save(STAGING / "catalog.json", list(pool.values()))
    candidates = [r for r in pool.values() if r["category"].startswith("search ")]
    creators = set()
    kept = []
    for row in candidates:
        artist = normalized(row["artist"])
        if artist not in creators:
            kept.append(row)
            creators.add(artist)
    with ThreadPoolExecutor(max_workers=3) as executor:
        flags = list(executor.map(lambda r: get_photo(r, STAGING/(str(r["id"])+".jpg")), kept))
    rows = [r for r, ok in zip(kept, flags) if ok]
    for start in range(0,len(rows),24):
        chunk = rows[start:start+24]
        canvas = Image.new("RGB", (780, 150*((len(chunk)+3)//4)), "white")
        draw = ImageDraw.Draw(canvas)
        for n,row in enumerate(chunk):
            x, y = n%4*195, n//4*150
            with Image.open(STAGING/(str(row["id"])+".jpg")) as img:
                img.thumbnail((190,127))
                canvas.paste(img,(x,y))
            draw.text((x,y+128),str(row["id"]),fill="black")
        canvas.save(STAGING/("desk"+str(start//24)+".jpg"))
    print("Desk search candidates retrieved",len(rows))

if __name__=="__main__":
    main()
