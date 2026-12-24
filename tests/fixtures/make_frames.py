"""Regenerate the Phase 1 fixture frames (deterministic).

    python tests/fixtures/make_frames.py

Writes 1280x800 BGR PNGs next to this file, imitating a Chrome window:
  page.png         baseline page (tab strip, toolbar, heading, form, 12 buttons)
  page_cursor.png  same page + a mouse-pointer arrow over a button
  page_caret.png   same page + a blinking text caret in the first input
  page_modal.png   same page with a dimmed backdrop and a dialog open
"""

from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 800
OUT = Path(__file__).parent
FONT = cv2.FONT_HERSHEY_SIMPLEX


def layout(button_dx: int = 0, button_dy: int = 0) -> list[tuple[str, str, tuple[int, int, int, int]]]:
    """Ground-truth interactive elements of ``page()``: (role, label, (x, y, w, h)) in image px."""
    out = []
    for i, label in enumerate(["Name", "Email", "Phone", "City"]):
        out.append(("textbox", label, (180, 190 + i * 60, 421, 35)))
    for i in range(12):
        x, y = 60 + (i % 4) * 200 + button_dx, 460 + (i // 4) * 70 + button_dy
        out.append(("button", f"Button {i + 1}", (x, y, 171, 45)))
    return out


def page(button_dx: int = 0, button_dy: int = 0) -> np.ndarray:
    img = np.full((H, W, 3), 255, np.uint8)
    cv2.rectangle(img, (0, 0), (W, 40), (222, 225, 230), -1)        # tab strip
    cv2.rectangle(img, (8, 6), (260, 40), (255, 255, 255), -1)      # active tab
    cv2.putText(img, "Task page", (20, 30), FONT, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 40), (W, 80), (245, 245, 245), -1)       # toolbar
    cv2.rectangle(img, (120, 48), (W - 120, 72), (232, 234, 237), -1)  # omnibox
    cv2.putText(img, "localhost:8000/t1", (135, 66), FONT, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(img, "Account settings", (60, 140), FONT, 1.1, (20, 20, 20), 2, cv2.LINE_AA)
    for i, label in enumerate(["Name", "Email", "Phone", "City"]):
        y = 190 + i * 60
        cv2.putText(img, label, (60, y + 20), FONT, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.rectangle(img, (180, y), (600, y + 34), (160, 160, 160), 1)
    colors = [(244, 133, 66), (200, 200, 200), (83, 168, 52), (53, 67, 234)]  # BGR: blue, grey, green, red
    for i in range(12):
        x, y = 60 + (i % 4) * 200 + button_dx, 460 + (i // 4) * 70 + button_dy
        cv2.rectangle(img, (x, y), (x + 170, y + 44), colors[i % 4], -1)
        cv2.putText(img, f"Button {i + 1}", (x + 30, y + 29), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def with_cursor(img: np.ndarray, x: int = 300, y: int = 470) -> np.ndarray:
    img = img.copy()
    arrow = np.array([[0, 0], [0, 17], [4, 13], [7, 20], [10, 19], [7, 12], [12, 12]], np.int32)
    pts = arrow + [x, y]
    cv2.fillPoly(img, [pts], (0, 0, 0))
    cv2.polylines(img, [pts], True, (255, 255, 255), 1)
    return img


def with_caret(img: np.ndarray) -> np.ndarray:
    img = img.copy()
    cv2.line(img, (186, 196), (186, 218), (0, 0, 0), 1)
    return img


def with_modal(img: np.ndarray) -> np.ndarray:
    img = img.copy()
    body = img[80:]
    body[:] = (body.astype(np.float32) * 0.45).astype(np.uint8)  # dim backdrop below toolbar
    x0, y0, x1, y1 = 390, 220, 890, 560
    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), -1)
    cv2.putText(img, "Delete account?", (x0 + 30, y0 + 60), FONT, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(img, "This cannot be undone.", (x0 + 30, y0 + 110), FONT, 0.6, (80, 80, 80), 1, cv2.LINE_AA)
    cv2.rectangle(img, (x0 + 260, y1 - 70), (x0 + 360, y1 - 26), (200, 200, 200), -1)
    cv2.rectangle(img, (x0 + 375, y1 - 70), (x0 + 475, y1 - 26), (53, 67, 234), -1)
    return img


def main() -> None:
    base = page()
    for name, img in {
        "page.png": base,
        "page_cursor.png": with_cursor(base),
        "page_caret.png": with_caret(base),
        "page_modal.png": with_modal(base),
    }.items():
        cv2.imwrite(str(OUT / name), img)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
