"""The probe session's target sheet: where an upright object stands, known to a millimeter in every wrist frame.

`docs/sim2real_grasp.md`, "The probe on the robot". A Letter sheet, landscape (A4 prints it whole too): ArUco markers around its border (14, 30 mm,
`DICT_5X5_100`: not the calibration board's dictionary), and in the middle the object's footprint, marked by four short
ticks just outside its circle (the object covers the center; the ticks barely show). A wrist or head frame that
sees two markers or more gives the sheet's pose (`detect`: `camera_from_sheet`), so the object's pose in that camera's
frame: no arm model, no head calibration in between. The truth's error: the placement on the ticks (~1 mm), the print's
scale (checked: the 100 mm bar, `scale`), the markers' corners (sub-pixel).

The sheet's frame: its origin at the footprint's center, x along the long side (right on the printed page), y up the
page, z out of the paper (up, on the table). An upright object's bottom center is at the origin, its axis along z.

  uv run --extra felix_jr python -m lerobot.felix_jr.sim2real.target_sheet --diameter-mm 45 --label pyri \
      --out scratch/sheet_pyri.pdf

Print at 100 % (no "fit to page") and measure the 100 mm bar: `probe_session --sheet-scale` takes the ratio.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# the page: US Letter, landscape; the markers inside what Letter and A4 share (279.4 x 210 mm), so either paper prints
# it whole at 100 % (an A4 page, 297 mm wide, cut its outer markers on a Letter printer: 2026-11-28)
PAGE_MM = (279.4, 215.9)
LAYOUT_MM = (279.4, 210.0)
MARKER_MM = 30.0
INSET_MM = (
    24.0  # a marker's center this far from the layout's edges (its edge 9 mm in: the printers' margins)
)
DICTIONARY = "DICT_5X5_100"
MIN_MARKERS = 2  # one marker's four corners give a poor pose
BORDER_PX = 3  # a marker with a corner this near the frame's edge is left out (cut by it)
OUTLIER_PX = 1.5  # a corner farther than this from the fit is an outlier
TICK_MM = (1.5, 7.0)  # the ticks: from this far outside the footprint's circle to this far
DPI = 300


def marker_centers_mm() -> np.ndarray:
    """(14, 2): the markers' centers in the sheet's frame (mm): five along the top and the bottom, two up each side."""
    half_x, half_y = LAYOUT_MM[0] / 2 - INSET_MM, LAYOUT_MM[1] / 2 - INSET_MM
    xs = np.linspace(-half_x, half_x, 5)
    rows = [(x, y) for y in (half_y, -half_y) for x in xs]
    sides = [(x, y) for x in (-half_x, half_x) for y in (-half_y / 3, half_y / 3)]
    return np.array(rows + sides)


def _dictionary() -> "cv2.aruco.Dictionary":
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))


def marker_corners_m(scale: float = 1.0) -> np.ndarray:
    """(14, 4, 3): each marker's corners in the sheet's frame (m), OpenCV's order (top-left, clockwise, as printed)."""
    s = MARKER_MM / 2
    offsets = np.array([[-s, s], [s, s], [s, -s], [-s, -s]])
    corners = marker_centers_mm()[:, None, :] + offsets[None]
    return scale * np.concatenate([corners, np.zeros((*corners.shape[:2], 1))], axis=-1) / 1000


def board(scale: float = 1.0) -> "cv2.aruco.Board":
    """The sheet as an OpenCV board (its markers' ids 0-13), its size `scale` times the design's (the print's)."""
    corners = marker_corners_m(scale).astype(np.float32)
    return cv2.aruco.Board(list(corners), _dictionary(), np.arange(len(corners)))


def render(diameter_mm: float, label: str = "", dpi: int = DPI) -> np.ndarray:
    """The sheet at `dpi` (a grayscale image, the page's size): markers, the footprint's ticks, a 100 mm bar."""
    ppm = dpi / 25.4
    w, h = (int(round(v * ppm)) for v in PAGE_MM)
    page = np.full((h, w), 255, np.uint8)

    def px(x_mm: float, y_mm: float) -> tuple[int, int]:
        return int(round((x_mm + PAGE_MM[0] / 2) * ppm)), int(round((PAGE_MM[1] / 2 - y_mm) * ppm))

    side = int(round(MARKER_MM * ppm))
    for i, (cx, cy) in enumerate(marker_centers_mm()):
        x0, y0 = px(cx - MARKER_MM / 2, cy + MARKER_MM / 2)
        page[y0 : y0 + side, x0 : x0 + side] = cv2.aruco.generateImageMarker(_dictionary(), i, side)
    r = diameter_mm / 2
    thick = max(1, int(round(0.5 * ppm)))
    for angle in np.radians([0, 90, 180, 270]):
        d = np.array([np.cos(angle), np.sin(angle)])
        a, b = (r + TICK_MM[0]) * d, (r + TICK_MM[1]) * d
        cv2.line(page, px(*a), px(*b), 0, thick)
    # the 100 mm bar (to check the print's scale) and the words, between the bottom markers' row and the footprint
    y_bar = -LAYOUT_MM[1] / 2 + INSET_MM + MARKER_MM / 2 + 12
    cv2.line(page, px(-50, y_bar), px(50, y_bar), 0, thick)
    for x in (-50, 50):
        cv2.line(page, px(x, y_bar - 2), px(x, y_bar + 2), 0, thick)
    text = f"probe target{(': ' + label) if label else ''}, {diameter_mm:g} mm across. Print at 100 %: the bar is 100 mm"
    cv2.putText(page, text, px(-60, y_bar + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.08 * ppm / 2, 0, thick)
    return page


def save_pdf(page: np.ndarray, path: Path, dpi: int = DPI) -> None:
    """The page as a PDF of its physical size (`dpi`)."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(page).save(path, resolution=float(dpi))


@dataclass(frozen=True)
class SheetPose:
    """The sheet seen in one frame: `camera_from_sheet` (4, 4, m), the markers used, the inlier corners' fit (px).

    `corners` of `found` were inliers (`OUTLIER_PX`).
    """

    camera_from_sheet: np.ndarray
    markers: int
    rms_px: float
    corners: int = 0
    found: int = 0


def detect(
    image_rgb: np.ndarray,
    matrix: np.ndarray,
    coeffs: np.ndarray | None = None,
    fisheye: bool = False,
    scale: float = 1.0,
) -> SheetPose | None:
    """The sheet's pose in a frame (RGB, through its lens: `matrix`, `coeffs`), or None with < `MIN_MARKERS` seen."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(_dictionary(), params).detectMarkers(gray)
    if ids is None:
        return None
    h, w = gray.shape
    keep = []
    for k, i in enumerate(ids.ravel()):
        c = np.asarray(corners[k]).reshape(4, 2)
        inside = (c.min(axis=0) >= BORDER_PX).all() and (
            c.max(axis=0) <= [w - 1 - BORDER_PX, h - 1 - BORDER_PX]
        ).all()
        if (
            0 <= i < len(marker_centers_mm()) and inside
        ):  # (a marker cut by the frame's edge: its corners off)
            keep.append(k)
    if len(keep) < MIN_MARKERS:
        return None
    sheet = marker_corners_m(scale)
    objects = np.concatenate([sheet[ids.ravel()[k]] for k in keep])
    pixels = np.concatenate([np.asarray(corners[k], np.float64).reshape(4, 2) for k in keep])
    return solve(objects, pixels, matrix, coeffs, fisheye)


def solve(
    objects: np.ndarray,
    pixels: np.ndarray,
    matrix: np.ndarray,
    coeffs: np.ndarray | None = None,
    fisheye: bool = False,
) -> SheetPose | None:
    """The pose from the markers' corners (objects (N, 3), m; pixels (N, 2), through the lens), or None.

    The corners are undistorted first, onto the same pinhole, and the pose solved there: EPnP on the raw pixels with
    the wrist camera's strong rational lens gave poses tens of pixels off, and RANSAC kept none (probe3_cyl50_sheet:
    no wrist frame "saw" the sheet with 5-10 markers in it). Then a fit on every corner and again without those far
    from it (far or grazing markers give a corner a few pixels off now and then); the residual in the undistorted
    pixels.
    """
    d = np.zeros(0) if coeffs is None else np.asarray(coeffs, np.float64)
    raw = pixels.reshape(-1, 1, 2).astype(np.float64)
    if fisheye:
        points = cv2.fisheye.undistortPoints(raw, matrix, d, P=matrix).reshape(-1, 2)
    elif d.size:
        points = cv2.undistortPoints(raw, matrix, d, P=matrix).reshape(-1, 2)
    else:
        points = pixels.astype(np.float64)
    # a fit on every corner, then again without those far from it (twice at most): OpenCV's RANSAC failed even on
    # exact corners of a steep view (the strong-lens test), where one fit on them all is exact
    keep = np.ones(len(objects), bool)
    for _ in range(3):
        if keep.sum() < 4 * MIN_MARKERS:
            return None
        ok, rvec, tvec = cv2.solvePnP(objects[keep], points[keep], matrix, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(objects[keep], points[keep], matrix, None, rvec, tvec)
        projected = cv2.projectPoints(objects, rvec, tvec, matrix, None)[0].reshape(-1, 2)
        residual = np.linalg.norm(projected - points, axis=1)
        within = residual < max(OUTLIER_PX, 3.0 * float(np.median(residual[keep])))
        if (within == keep).all():
            break
        keep = within
    keep &= residual < OUTLIER_PX
    if keep.sum() < 4 * MIN_MARKERS:
        return None
    use = np.flatnonzero(keep)
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(rvec)[0]
    pose[:3, 3] = tvec.ravel()
    rms = float(np.sqrt(np.mean(residual[keep] ** 2)))
    markers = len({int(k) // 4 for k in use})
    return SheetPose(pose, markers, rms, int(keep.sum()), len(objects))


# ---- the calibration's ChArUco board as the target ---------------------------------------------------------------

TARGETS = ("sheet", "charuco")


def charuco_board() -> "Any":
    """The board printed for the calibration (`calibration.boards.PRINTED_BOARD`: 9 x 7 squares of 25 mm)."""
    from lerobot.felix_jr.calibration.boards import PRINTED_BOARD, parse_board

    return parse_board(PRINTED_BOARD)


def board_from_footprint(board: Any) -> np.ndarray:
    """The footprint's frame in the board's (4, 4): the board's middle (the middle square's center, 9 x 7), z up.

    OpenCV's board frame: its origin the outer top-left corner, x along the columns, y down the rows, z into the
    board; the footprint's: x the same, y up the rows, z out of the board (up, on the table).
    """
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:2, 3] = [board.cols * board.square_m / 2, board.rows * board.square_m / 2]
    return pose


def detect_charuco(
    image_rgb: np.ndarray, matrix: np.ndarray, coeffs: np.ndarray | None = None, fisheye: bool = False
) -> SheetPose | None:
    """The footprint's pose (as `detect`'s) from the ChArUco board, the object standing on its middle square.

    The corners the object hides are not found (each is named by the markers beside it); a corner its edge pulls off
    is dropped (`OUTLIER_PX` from a first fit) and the pose solved again.
    """
    from lerobot.felix_jr.calibration.boards import MIN_POINTS, board_pose

    board = charuco_board()
    found = board.detect(image_rgb)
    if found is None:
        return None
    d = np.zeros(0) if coeffs is None else np.asarray(coeffs, np.float64)

    def residuals(camera_from_board: np.ndarray, ids: np.ndarray, pixels: np.ndarray) -> np.ndarray:
        rvec = cv2.Rodrigues(camera_from_board[:3, :3])[0]
        tvec = camera_from_board[:3, 3]
        objects = board.points(ids).reshape(-1, 1, 3)
        if fisheye:
            projected = cv2.fisheye.projectPoints(objects, rvec, tvec, matrix, d)[0]
        else:
            projected = cv2.projectPoints(objects, rvec, tvec, matrix, d if d.size else None)[0]
        return np.linalg.norm(projected.reshape(-1, 2) - pixels, axis=1)

    try:
        pose = board_pose(board, found, matrix, d, fisheye)
        keep = residuals(pose, found.ids, found.pixels) < OUTLIER_PX
        if keep.sum() < MIN_POINTS:
            return None
        from lerobot.felix_jr.calibration.boards import Detection

        kept = Detection(found.ids[keep], found.pixels[keep])
        pose = board_pose(board, kept, matrix, d, fisheye)
    except ValueError:
        return None
    rms = float(np.sqrt(np.mean(residuals(pose, kept.ids, kept.pixels) ** 2)))
    return SheetPose(pose @ board_from_footprint(board), len(kept), rms, len(kept), len(found))


def detect_target(
    target: str,
    image_rgb: np.ndarray,
    matrix: np.ndarray,
    coeffs: np.ndarray | None = None,
    fisheye: bool = False,
    scale: float = 1.0,
) -> SheetPose | None:
    """The footprint's pose from `target` ("sheet": this module's, its print's `scale`; "charuco": the board's)."""
    if target == "charuco":
        return detect_charuco(image_rgb, matrix, coeffs, fisheye)
    if target != "sheet":
        raise ValueError(f"no target {target!r}: {TARGETS}")
    return detect(image_rgb, matrix, coeffs, fisheye, scale)


def main(argv: list[str] | None = None) -> None:
    """Write the sheet for an object's diameter as a PDF (the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--diameter-mm", type=float, required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    save_pdf(render(args.diameter_mm, args.label), args.out)
    print(f"wrote {args.out}: print at 100 % and measure the bar (100 mm)")


if __name__ == "__main__":
    main()
