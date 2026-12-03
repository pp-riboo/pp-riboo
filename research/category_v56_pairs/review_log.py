"""Consolidate review counts and discard only this acquisition's temporary files."""
import shutil
from pathlib import Path
from acquire import HERE,STAGE,read,save

def main():
    assert STAGE.resolve()==(HERE/"staging").resolve()
    assert (HERE/"frozen.json").is_file() and (HERE/"manifest.json").is_file()
    if (HERE/"review-audit.json").exists():return
    clips=[read(p) for p in sorted(STAGE.glob("s[0-9][0-9][0-9]c*e*.json"))]
    named=set(r["name"] for r in clips)
    groups={(r["name"],r["code"].split("e")[-1]) for r in clips}
    log=dict(reviewed_camera_sequences=len(clips),reviewed_camera_publishers=len(named),
             distinct_publisher_episode_ids=len(groups),retained_events=len(read(HERE/"manifest.json")["rows"]),
             initial_source_query="Primary dataset API keyword and task cards, pinned original revision, public download without login",
             outright_exclusion_reasons=["moving wrist or camera","object inconsistent with a LEGO brick despite generic task text",
             "uncertain removal or fragment still visible","faces, people, badges, legible personal content, or ambiguous background",
             "low visibility, duplicate-like placement, or original area covered after placement"],
             whole_definition="last designated brick moved away from its desk location into an opaque container; no visible LEGO remains",
             regional_definition="original desk location is clearly empty but a brick remains visible elsewhere",
             no_source_or_model_scores_used=True)
    save(HERE/"review-audit.json",log)
    # Nothing except this script's temporary campaign copies is created here.
    # The final files and their hashes have already been copied under photos/.
    shutil.rmtree(STAGE)
    print("Purged temporary candidate media and contact sheets for",len(clips),"camera sequences")

if __name__=="__main__":main()
