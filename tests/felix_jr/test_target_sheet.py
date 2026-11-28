"""The probe session's target sheet: its pose found in a frame that sees it (`sim2real/target_sheet.py`)."""

import cv2
import numpy as np
import pytest

from lerobot.felix_jr.sim2real import target_sheet as ts

K = np.array([[420.0, 0.0, 320.0], [0.0, 420.0, 240.0], [0.0, 0.0, 1.0]])
DPI = 200


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """camera_from_sheet for a camera at `eye` (sheet frame, m) looking at `target` (OpenCV: z ahead, y down)."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])  # rows: the camera's axes in the sheet's frame
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = r, -r @ eye
    return pose


def view(page, camera_from_sheet, scale=1.0, page_mm=ts.PAGE_MM):
    """The page as `K` sees it: page pixels -> the sheet's plane (m) -> the camera, one homography."""
    ppm = DPI / 25.4 / scale
    # (a page pixel's center at its index: the page's edge at -0.5)
    page_to_sheet = np.array(
        [
            [1 / ppm / 1000, 0, 0.5 / ppm / 1000 - page_mm[0] / 2000 * scale],
            [0, -1 / ppm / 1000, page_mm[1] / 2000 * scale - 0.5 / ppm / 1000],
            [0, 0, 1],
        ]
    )
    rt = camera_from_sheet[:3][:, [0, 1, 3]]
    homography = K @ rt @ page_to_sheet
    gray = cv2.warpPerspective(page, homography, (640, 480), flags=cv2.INTER_AREA, borderValue=90)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


@pytest.fixture(scope="module")
def page():
    return ts.render(45.0, "pyri", dpi=DPI)


def test_the_layout_keeps_the_middle_clear_and_the_markers_on_the_page():
    centers = ts.marker_centers_mm()
    assert len(centers) == 14 and len(np.unique(centers, axis=0)) == 14
    assert np.min(np.linalg.norm(centers, axis=1)) > 60  # (the object, up to 60 mm across, well inside)
    corners = 1000 * ts.marker_corners_m()[..., :2]
    assert np.all(
        np.abs(corners) <= np.array(ts.LAYOUT_MM) / 2 - 8
    )  # (on A4 and Letter alike, past the margins)


@pytest.mark.parametrize(
    ("eye", "target"),
    [
        ((-0.20, 0.0, 0.10), (0.0, 0.0, 0.03)),  # a side view at the object, the far markers behind it
        ((-0.14, 0.08, 0.06), (0.0, 0.0, 0.04)),  # nearer, off to one side, lower
        ((0.05, -0.25, 0.20), (0.0, 0.0, 0.0)),  # from above, the head's way
    ],
)
def test_the_pose_is_found_to_a_millimeter(page, eye, target):
    truth = look_at(np.array(eye), target)
    seen = ts.detect(view(page, truth), K)
    assert seen is not None and seen.markers >= ts.MIN_MARKERS
    # the footprint's center (the object's bottom) and a point 10 cm up its axis, in the camera's frame
    points = np.array([[0, 0, 0, 1], [0, 0, 0.1, 1]]).T
    error = np.linalg.norm((seen.camera_from_sheet @ points - truth @ points)[:3], axis=0)
    assert error.max() < 1e-3, error
    assert seen.rms_px < 1.0  # (the corners' sub-pixel noise in a warped render: ~0.6 px)


def test_a_print_off_scale_is_read_with_its_scale(page):
    truth = look_at(np.array([-0.2, 0.0, 0.1]), (0.0, 0.0, 0.03))
    printed = view(page, truth, scale=0.97)  # (printed "to fit": 3 % small)
    origin = np.array([0, 0, 0.1, 1])
    wrong = ts.detect(printed, K)
    right = ts.detect(printed, K, scale=0.97)
    assert np.linalg.norm((right.camera_from_sheet @ origin - truth @ origin)[:3]) < 1e-3
    assert np.linalg.norm((wrong.camera_from_sheet @ origin - truth @ origin)[:3]) > 4e-3


def test_no_pose_from_one_marker_or_none(page):
    blank = np.full((480, 640, 3), 200, np.uint8)
    assert ts.detect(blank, K) is None
    one = blank.copy()
    marker = cv2.aruco.generateImageMarker(ts._dictionary(), 3, 120)
    one[100:220, 100:220] = marker[..., None]
    assert ts.detect(one, K) is None


def test_the_pdf_is_the_page_s_size(tmp_path, page):
    from PIL import Image

    path = tmp_path / "sheet.pdf"
    ts.save_pdf(ts.render(45.0), path)
    assert path.stat().st_size > 1000
    # (Pillow's PDF page size is the image's at its resolution: 297 x 210 mm at 300 dpi)
    img = Image.fromarray(ts.render(45.0))
    assert abs(img.size[0] / ts.DPI * 25.4 - ts.PAGE_MM[0]) < 0.2


@pytest.mark.parametrize(
    ("eye", "target"),
    [
        ((-0.20, 0.0, 0.10), (0.0, 0.0, 0.03)),
        ((-0.14, 0.08, 0.06), (0.0, 0.0, 0.04)),
        ((0.05, -0.25, 0.2), (0, 0, 0)),
    ],
)
def test_the_charuco_board_gives_the_footprint_with_the_object_hiding_its_middle(eye, target):
    board = ts.charuco_board()
    page_mm = (1000 * board.cols * board.square_m, 1000 * board.rows * board.square_m)
    page = board.image(DPI / 0.0254)
    truth = look_at(np.array(eye), target)
    frame = view(page, truth, page_mm=page_mm)
    # the object: a disk 45 mm across hiding the middle square and the corners about it (drawn on the frame)
    rim = np.array(
        [
            [0.0225 * np.cos(a), 0.0225 * np.sin(a), z, 1]
            for a in np.linspace(0, 2 * np.pi, 60)
            for z in (0, 0.13)
        ]
    )
    cam = (truth @ rim.T)[:3]
    uv = (K @ cam)[:2] / (K @ cam)[2]
    hull = cv2.convexHull(uv.T.astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(frame, hull, (150, 120, 90))
    seen = ts.detect_target("charuco", frame, K)
    assert seen is not None
    points = np.array([[0, 0, 0, 1], [0, 0, 0.1, 1]]).T
    error = np.linalg.norm((seen.camera_from_sheet @ points - truth @ points)[:3], axis=0)
    assert error.max() < 1e-3, error


# the right wrist camera's lens (calib_20261119_joint.urdf: rational, strong): EPnP on its raw pixels gave poses tens of
# pixels off (probe3_cyl50_sheet)
WRIST_K = np.array([[341.5, 0.0, 315.2], [0.0, 340.3, 261.0], [0.0, 0.0, 1.0]])
WRIST_D = np.array([-0.7133, 1.5386, -0.0025, -0.0034, -1.8578, -0.7941, 1.6982, -1.9364, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize(
    ("eye", "target"),
    [
        ((-0.20, 0.0, 0.10), (0.0, 0.0, 0.03)),
        ((-0.12, 0.05, 0.08), (0.0, 0.0, 0.05)),
        ((-0.08, -0.03, 0.12), (0, 0, 0)),
    ],
)
def test_the_pose_through_a_strong_lens(eye, target):
    truth = look_at(np.array(eye), target)
    corners = ts.marker_corners_m().reshape(-1, 3)
    rvec = cv2.Rodrigues(truth[:3, :3])[0]
    pixels = cv2.projectPoints(corners, rvec, truth[:3, 3], WRIST_K, WRIST_D)[0].reshape(-1, 2)
    cam = corners @ truth[:3, :3].T + truth[:3, 3]
    seen = (
        (cam[:, 2] > 0.02)
        & (pixels[:, 0] > 5)
        & (pixels[:, 0] < 635)
        & (pixels[:, 1] > 5)
        & (pixels[:, 1] < 475)
    )
    seen = seen.reshape(-1, 4).all(axis=1).repeat(4)  # (whole markers only)
    rng = np.random.default_rng(0)
    noisy = pixels[seen] + rng.normal(0, 0.3, (seen.sum(), 2))
    noisy[0] += 6.0  # (a corner pulled off)
    pose = ts.solve(corners[seen], noisy, WRIST_K, WRIST_D)
    assert pose is not None and pose.corners < seen.sum()  # (the bad corner left out)
    points = np.array([[0, 0, 0, 1], [0, 0, 0.1, 1]]).T
    error = np.linalg.norm((pose.camera_from_sheet @ points - truth @ points)[:3], axis=0)
    assert error.max() < 1e-3, error
