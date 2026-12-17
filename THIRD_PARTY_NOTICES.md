# Third-party notices

LEGO is a trademark of the LEGO Group. This independent prototype is not an official LEGO product.

## LDraw geometry

Converted geometry is distributed with the source attribution and license records under `unity/Assets/Yaneodo/Resources/Lego/`:

- `LDraw-notices.txt`: source, conversion changes, author and per-part license records.
- `CAreadme.txt`, `CAlicense.txt`, `CAlicense4.txt`: original redistribution terms.
- LEGO 21340 OMR model: Vincent Messenet [Cheenzo], CCAL 2.0, as recorded in the notices.
- LEGO 31040 OMR model: Philippe Hurbain [Philo], CCAL 2.0, with original headers in `assets/guides/car32/sources/31040.ldr`.
- LEGO 31146: manually reconstructed partial model, not a whole-set original OMR model. Preserve `unity/Assets/Yaneodo/Resources/Truck31146/NOTICE.txt` and `assets/guides/truck31146/authored/NOTICE.txt` with the converted geometry.

Geometry was converted to metres and triangle data; instruction-step subsets are derived assets. Generated previews retain these source obligations. OMR is a model repository, not an AI model generation service.

## Font

Noto Sans CJK KR is bundled with its `OFL.txt` in `unity/Assets/Yaneodo/Resources/Fonts/`. Preserve the font license.

## Other dependencies and data

Unity packages, Python packages, pretrained weights and research datasets retain their own terms. The legacy snapshot excluded original manuals and private model files. See the current preview details below. Source URLs in preparation scripts are references, not blanket permission to republish their contents. Public authorship/license credits intentionally remain; these are not the developer's private identity.

## v88 preview

- The 31146 guide uses the LDraw model credited to Marc Giraudet under CC BY 2.0. See [assembly credits](unity/Assets/Yaneodo/Resources/AssemblyCredits.txt) and the [17 other models and their contributors](unity/Assets/Yaneodo/Resources/Workshop/credits.txt). Conversion includes triangulation, normalization, per-step positions, views, masks, videos, and synthetic examples. Part 66897 by Philippe Hurbain uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Earlier reconstruction notes apply to the older Truck31146 resources.
- The app uses [the original LEGO 31146 instructions, booklet 6497655](https://www.lego.com/cdn/product-assets/product.bi.core.pdf/6497655.pdf) for the illustrated pages. The booklet is an unchanged resource for the in-app viewer. Copyright remains with its rights holder. No project license is granted for LEGO instructions, names, or logos.
- The project capture checklist, demo and synthetic practice examples are separate from the official instructions. Public attribution records are maintained. The app ships inference weights, compiled comparison code and guide resources. Full training checkpoints, calibration photos, raw datasets, credentials and developer logs are excluded.
