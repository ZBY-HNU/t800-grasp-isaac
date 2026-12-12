#!/usr/bin/env python3
"""AprilTag stickers for the tabletop of table_3 (1.20 m x 0.60 m).

Generates, into ``vision_grasp/apriltag/``:

  tag36h11_id{10..13}_100mm.png   100 mm code + one module of quiet zone
  tag36h11_id{10..13}_100mm.pdf   one tag per page, print at 100 %
  table_3_tag_placement.pdf       top-view placement drawing
  tag_layout.json                 machine-readable poses (table frame)

and ``vision_grasp/table_3_tagged.usda``: the table with the four stickers
lying flat on its top surface, two near each end (x = +/-0.45, y = +/-0.15).

Why this layout: the table has no solid end panel (only legs + a crossbeam),
so vertical stickers would hang in the air; the top surface is the only large
flat area. Each end gets two tags (ids 10/11 near, 12/13 far) so a robot at
either end sees a pair, which resolves the 180 deg yaw ambiguity and survives
one tag being covered by a hand.

Run:
    /home/aris/venvs/isaacsim/bin/python vision_grasp/make_table3_tags.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "apriltag"
LAYOUT = OUT / "tag_layout.json"
USD = HERE / "table_3_tagged.usda"

FAMILY = "DICT_APRILTAG_36h11"
MODULES = 8  # 6x6 data + one-module black border on each side
TAG_M = 0.10
QUIET = TAG_M / MODULES  # one module
PATCH_M = TAG_M + 2 * QUIET  # 125 mm
HALF = PATCH_M / 2

TABLE_SIZE = (1.20, 0.60)  # X (long), Y (wide)
TABLE_TOP_Z = 0.80
TAG_Z = TABLE_TOP_Z + 0.0005  # 0.5 mm above the tabletop, no z-fighting
TAG_X = 0.45  # 0.15 m in from each end
TAG_Y = 0.15

# (id, face) with face = "near" (-x end) or "far" (+x end)
TAGS = [
    (10, "near", +TAG_Y),
    (11, "near", -TAG_Y),
    (12, "far", +TAG_Y),
    (13, "far", -TAG_Y),
]

MM_PER_INCH = 25.4


def marker_image(tag_id: int, pixels: int = 640) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, FAMILY))
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, pixels)
    quiet = round(pixels / MODULES)
    return cv2.copyMakeBorder(marker, quiet, quiet, quiet, quiet,
                              cv2.BORDER_CONSTANT, value=255)


def write_textures() -> None:
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, FAMILY)),
        cv2.aruco.DetectorParameters(),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    for tag_id, _face, _y in TAGS:
        image = marker_image(tag_id)
        path = OUT / f"tag36h11_id{tag_id}_100mm.png"
        if not cv2.imwrite(str(path), image):
            raise RuntimeError(f"failed to write {path}")
        _, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        found = [] if ids is None else [int(v) for v in ids.ravel()]
        if found != [tag_id]:
            raise RuntimeError(f"{path}: decoded {found}, expected {tag_id}")
        print(f"  texture {path.name}  {image.shape[1]}x{image.shape[0]} px")


def tag_pdf(tag_id: int) -> None:
    """A4 page with the 100 mm code, 125 mm patch crop marks and a label."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, FAMILY))
    code_px = 640
    code = cv2.aruco.generateImageMarker(dictionary, tag_id, code_px)
    step = code_px / (MODULES - 2)  # data+border area inside the quiet zone

    code_mm = TAG_M * 1000
    patch_mm = PATCH_M * 1000
    quiet_mm = quiet = (patch_mm - code_mm) / 2

    fig = plt.figure(figsize=(210 / MM_PER_INCH, 297 / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 210)
    ax.set_ylim(0, 297)
    ax.set_aspect("equal")
    ax.axis("off")

    x0 = (210 - patch_mm) / 2
    y0 = (297 - patch_mm) / 2
    # quiet zone
    ax.add_patch(Rectangle((x0, y0), patch_mm, patch_mm, facecolor="white",
                           edgecolor="0.6", linewidth=0.4))
    # code modules
    module = code_mm / (MODULES - 2)
    for row in range(MODULES - 2):
        for col in range(MODULES - 2):
            px = int((col + 0.5) * step)
            py = int((row + 0.5) * step)
            if code[py, px] < 128:
                ax.add_patch(Rectangle(
                    (x0 + quiet_mm + col * module,
                     y0 + quiet_mm + (MODULES - 3 - row) * module),
                    module, module, facecolor="black", edgecolor="none"))
    # crop marks
    for cx in (x0, x0 + patch_mm):
        for cy in (y0, y0 + patch_mm):
            ax.plot([cx - 4, cx], [cy, cy], color="0.3", linewidth=0.5)
            ax.plot([cx, cx], [cy - 4, cy], color="0.3", linewidth=0.5)
    ax.text(105, y0 - 22, f"AprilTag {FAMILY.replace('DICT_APRILTAG_', '')}  id {tag_id}",
            ha="center", va="center", fontsize=11)
    ax.text(105, y0 - 30, f"code {code_mm:.1f} mm   patch {patch_mm:.1f} mm   "
                          "print at 100 % / actual size", ha="center", va="center", fontsize=8)
    ax.text(105, y0 - 38, "verify the code square measures 100.0 mm before sticking",
            ha="center", va="center", fontsize=8, color="0.3")
    path = OUT / f"tag36h11_id{tag_id}_100mm.pdf"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  pdf     {path.name}")


def placement_pdf() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(297 / MM_PER_INCH, 210 / MM_PER_INCH))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0])
    view_top = fig.add_subplot(gs[0])
    view_zoom = fig.add_subplot(gs[1])

    # Whole table, patches drawn to scale.
    view_top.set_xlim(-0.75, 0.75)
    view_top.set_ylim(-0.45, 0.45)
    view_top.set_aspect("equal")
    view_top.set_title("top view (table frame), patches to scale", fontsize=9)
    view_top.add_patch(Rectangle((-0.60, -0.30), 1.20, 0.60, facecolor="0.92",
                                 edgecolor="0.3", lw=0.8))
    for tag_id, face, y in TAGS:
        x = TAG_X if face == "far" else -TAG_X
        view_top.add_patch(Rectangle((x - HALF, y - HALF), PATCH_M, PATCH_M,
                                     facecolor="black"))
        view_top.plot([x], [y], "o", ms=2, color="tab:red")
        view_top.text(x, y + HALF + 0.03, str(tag_id), fontsize=7, ha="center")
    view_top.axhline(0, color="0.7", lw=0.5)
    view_top.set_xlabel("x [m]")
    view_top.set_ylabel("y [m]")

    # Near-end detail with dimensions.
    view_zoom.set_xlim(-0.66, -0.26)
    view_zoom.set_ylim(-0.36, 0.36)
    view_zoom.set_aspect("equal")
    view_zoom.set_title("near end detail (x<0), dims in m", fontsize=9)
    view_zoom.add_patch(Rectangle((-0.60, -0.30), 1.20, 0.60, facecolor="0.94",
                                  edgecolor="0.3", lw=0.8))
    for tag_id, face, y in TAGS:
        if face != "near":
            continue
        view_zoom.add_patch(Rectangle((-TAG_X - HALF, y - HALF), PATCH_M, PATCH_M,
                                      facecolor="black"))
        view_zoom.text(-TAG_X, y, str(tag_id), color="white", ha="center",
                       va="center", fontsize=7)
    view_zoom.annotate("", xy=(-0.60, 0.34), xytext=(-TAG_X, 0.34),
                       arrowprops=dict(arrowstyle="<->", lw=0.6))
    view_zoom.text((-0.60 - TAG_X) / 2, 0.355, "0.15", fontsize=7, ha="center")
    view_zoom.annotate("", xy=(-0.29, -TAG_Y), xytext=(-0.29, TAG_Y),
                       arrowprops=dict(arrowstyle="<->", lw=0.6))
    view_zoom.text(-0.277, 0, "0.30", fontsize=7, rotation=90, va="center")
    view_zoom.text(-TAG_X, -TAG_Y - HALF - 0.035,
                   f"patch {PATCH_M * 1000:.0f} mm / code {TAG_M * 1000:.0f} mm",
                   fontsize=6.5, ha="center")
    view_zoom.set_xlabel("x [m]")

    path = OUT / "table_3_tag_placement.pdf"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  pdf     {path.name}")


def quad(name: str, pts, normal, tex: str, mat: str) -> str:
    p = ", ".join(f"({x:.6f}, {y:.6f}, {z:.6f})" for x, y, z in pts)
    n = ", ".join(f"({normal[0]}, {normal[1]}, {normal[2]})" for _ in range(4))
    return f"""        def Mesh "{name}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform bool doubleSided = 1
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0, 1, 2, 3]
            rel material:binding = </Table/Tags/Looks/{mat}>
            normal3f[] normals = [{n}] (
                interpolation = "vertex"
            )
            point3f[] points = [{p}]
            texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (
                interpolation = "vertex"
            )
            uniform token subdivisionScheme = "none"
        }}
"""


def material(name: str, tex: str) -> str:
    return f"""            def Material "{name}"
            {{
                token outputs:surface.connect = </Table/Tags/Looks/{name}/PreviewSurface.outputs:surface>

                def Shader "PreviewSurface"
                {{
                    uniform token info:id = "UsdPreviewSurface"
                    color3f inputs:diffuseColor.connect = </Table/Tags/Looks/{name}/DiffuseTex.outputs:rgb>
                    float inputs:metallic = 0
                    float inputs:roughness = 0.95
                    float inputs:specular = 0.1
                    token outputs:surface
                }}

                def Shader "DiffuseTex"
                {{
                    uniform token info:id = "UsdUVTexture"
                    float4 inputs:bias = (0, 0, 0, 0)
                    asset inputs:file = @./apriltag/{tex}@
                    float4 inputs:scale = (1, 1, 1, 1)
                    token inputs:sourceColorSpace = "sRGB"
                    float2 inputs:st.connect = </Table/Tags/Looks/{name}/StReader.outputs:result>
                    token inputs:wrapS = "clamp"
                    token inputs:wrapT = "clamp"
                    float3 outputs:rgb
                }}

                def Shader "StReader"
                {{
                    uniform token info:id = "UsdPrimvarReader_float2"
                    token inputs:varname = "st"
                    float2 outputs:result
                }}
            }}
"""


def write_usd() -> None:
    parts = []
    mats = []
    for tag_id, face, y in TAGS:
        cx = TAG_X if face == "far" else -TAG_X
        # Image "right" (u) and "up" (v) in the table frame.  v points away
        # from the end the tag belongs to, so the tag reads upright for a
        # camera standing at that end; u x v = +z.
        u = (0.0, -1.0) if face == "near" else (0.0, 1.0)
        v = (1.0, 0.0) if face == "near" else (-1.0, 0.0)

        def corner(su: float, sv: float) -> tuple[float, float, float]:
            return (cx + su * HALF * u[0] + sv * HALF * v[0],
                    y + su * HALF * u[1] + sv * HALF * v[1],
                    TAG_Z)

        pts = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)]
        mat = f"Tag{tag_id}"
        parts.append(quad(f"Tag_{tag_id}", pts, (0.0, 0.0, 1.0),
                          f"tag36h11_id{tag_id}_100mm.png", mat))
        mats.append(material(mat, f"tag36h11_id{tag_id}_100mm.png"))

    text = f"""#usda 1.0
(
    defaultPrim = "Table"
    metersPerUnit = 1
    upAxis = "Z"
)

# table_3 with four AprilTag 36h11 stickers (ids 10-13) lying flat on the
# tabletop, two near each end (x = +/-{TAG_X:.2f} m, y = +/-{TAG_Y:.2f} m).
# Code 100 mm, patch {PATCH_M * 1000:.0f} mm, normals +z, so a robot standing
# at either end can localise the table.
def Xform "Table" (
    prepend references = @./table_3/table_3.usda@
)
{{
    def Scope "Tags"
    {{
{''.join(parts)}
        def Scope "Looks"
        {{
{''.join(mats)}
        }}
    }}
}}
"""
    USD.write_text(text)
    print(f"  usd     {USD.name}")


def main() -> None:
    print("generating table_3 end tags")
    write_textures()
    for tag_id, _face, _y in TAGS:
        tag_pdf(tag_id)
    placement_pdf()
    write_usd()

    half_x = TABLE_SIZE[0] / 2
    layout = {
        "dictionary": FAMILY,
        "tag_size_m": TAG_M,
        "quiet_zone_m": QUIET,
        "patch_size_m": PATCH_M,
        "table_size_m": list(TABLE_SIZE),
        "table_top_z_m": TABLE_TOP_Z,
        "min_side_px": 8.0,
        "max_reprojection_px": 3.0,
        "ambiguity_gap_px": 0.02,
        "tags": [
            {
                "id": tag_id,
                "face": face,
                "center_table_m": [TAG_X if face == "far" else -TAG_X, y, TAG_Z],
                "normal_table": [0.0, 0.0, 1.0],
                "up_table": [1.0, 0.0, 0.0] if face == "near" else [-1.0, 0.0, 0.0],
                "size_m": TAG_M,
            }
            for tag_id, face, y in TAGS
        ],
        "note": "Flat stickers on the tabletop, two near each end: "
                "x=+/-0.45 m (0.15 m in from the ends), y=+/-0.15 m, "
                "normals +z. Tag 'up' points away from its end so it reads "
                "upright for a camera standing at that end.",
    }
    LAYOUT.write_text(json.dumps(layout, indent=2) + "\n")
    print(f"  json    {LAYOUT.name}")
    print(f"patch {PATCH_M * 1000:.1f} mm, code {TAG_M * 1000:.1f} mm")


if __name__ == "__main__":
    main()
