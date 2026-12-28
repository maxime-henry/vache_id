"""Read the yellow ear tags of French cattle: a hint for the operator, never enough on its own to name a cow.

Tags are found by their colour, then their largest row of digits (the work number) is read: with Tesseract when
pytesseract and its program are installed, else by comparing each dark blob with rendered digits.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import pytesseract
except ImportError:
    pytesseract = None

# Yellow plastic in OpenCV's HSV (hue 0-179), from shade to direct light. Straw is paler.
HSV_LOW = (15, 100, 90)
HSV_HIGH = (38, 255, 255)
# Smaller than this, digits are a few pixels tall and cannot be read.
MIN_TAG_SIDE = 20
MAX_TAG_AREA = 0.25
ASPECT = (0.5, 2.5)
# Share of its rotated bounding rectangle that a tag's outline fills.
RECTANGULARITY = 0.65
MAX_TAGS = 3
# Height a tag is scaled to before reading.
READ_HEIGHT = 160
# Black digits are far darker than the yellow around them (grey levels), and cover only part of the tag.
MIN_CONTRAST = 60
INK_SHARE = (0.04, 0.6)
# Readings from this score on are worth showing against the herd; below, they are guesses.
TRUSTED_SCORE = 0.5
# Neither reader is ever certain.
TESSERACT_CAP = 0.95
TEMPLATE_CAP = 0.8
# A blob counts as a digit from this correlation with its template, this far ahead of any other digit.
MIN_CORRELATION = 0.65
MIN_LEAD = 0.03
# Closed loops of each digit 0-9 (a 4 is open in some fonts): a 6 cannot pass for a 5.
HOLES = ((1,), (0,), (0,), (0,), (0, 1), (0,), (1,), (0,), (2,), (1,))
# Tags are convex but for their neck. Beside the digits, at most this share of the convex hull may be missing:
# a bigger bite may have taken a digit with it.
SOLIDITY = 0.8
NOTCHED = 0.04
GLYPH = (24, 36)
MAX_DIGITS = 80
VIEWS = ("face", "flank", "unknown")
# A cow seen from the side is clearly wider than tall.
FLANK_ASPECT = 1.25
MIN_VIEW_AREA = 0.02


def infer_view(box: list[int] | tuple[int, ...] | None, image_size: tuple[int, int]) -> str:
    """"face" or "flank" from the shape of the cow's box in an image of `image_size`: a rough first guess."""
    if not box:
        return "unknown"
    width, height = box[2] - box[0], box[3] - box[1]
    if width <= 0 or height <= 0 or width * height < MIN_VIEW_AREA * image_size[0] * image_size[1]:
        return "unknown"
    return "flank" if width >= FLANK_ASPECT * height else "face"


def _glyph(ink: np.ndarray) -> np.ndarray:
    """A digit's blob cut to its ink and centred on a GLYPH canvas, keeping its shape (a 1 stays narrow)."""
    rows, columns = np.nonzero(ink)
    ink = ink[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    scale = min((GLYPH[0] - 4) / ink.shape[1], (GLYPH[1] - 4) / ink.shape[0])
    width, height = max(1, round(ink.shape[1] * scale)), max(1, round(ink.shape[0] * scale))
    canvas = np.zeros((GLYPH[1], GLYPH[0]), dtype=np.float32)
    left, top = (GLYPH[0] - width) // 2, (GLYPH[1] - height) // 2
    canvas[top:top + height, left:left + width] = cv2.resize(ink.astype(np.float32), (width, height),
                                                             interpolation=cv2.INTER_AREA)
    return canvas


def _templates() -> list[list[np.ndarray]]:
    """Each digit 0-9 in a few sans-serif shapes and weights."""
    font = ImageFont.load_default(size=80)
    templates = []
    for digit in "0123456789":
        shapes = []
        for stroke in (0, 2, 4):
            image = Image.new("L", (120, 140))
            ImageDraw.Draw(image).text((30, 20), digit, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
            shapes.append(_glyph(np.asarray(image) > 127))
        for face in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
            for thickness in (6, 10):
                canvas = np.zeros((140, 120), dtype=np.uint8)
                cv2.putText(canvas, digit, (25, 110), face, 3.5, 255, thickness, cv2.LINE_AA)
                shapes.append(_glyph(canvas > 127))
        templates.append(shapes)
    return templates


def _holes(ink: np.ndarray) -> int:
    """Closed loops in a blob, specks left aside."""
    contours, hierarchy = cv2.findContours(np.pad(ink, 1).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return sum(parent >= 0 and cv2.contourArea(contour) >= 0.01 * ink.size
               for contour, (_, _, _, parent) in zip(contours, hierarchy[0]))


def _match_digits(glyphs: list[np.ndarray]) -> tuple[str, float] | None:
    """The number spelled by the blobs and its score, or None when any of them is in doubt."""
    templates = _templates()
    number, weakest = "", 1.0
    for ink in glyphs:
        glyph, holes = _glyph(ink), _holes(ink)
        scores = [max(float(cv2.matchTemplate(glyph, shape, cv2.TM_CCOEFF_NORMED)[0, 0]) for shape in shapes)
                  if holes in loops else -1.0 for shapes, loops in zip(templates, HOLES)]
        second, best = np.sort(scores)[-2:]
        if best < MIN_CORRELATION or best - second < MIN_LEAD:
            return None
        number += str(int(np.argmax(scores)))
        weakest = min(weakest, float(best))
    return number, TEMPLATE_CAP * weakest


def _tesseract(line: np.ndarray) -> tuple[str, float] | None:
    """Tesseract's reading of a line of black digits on white, or None without it."""
    if pytesseract is None:
        return None
    try:
        data = pytesseract.image_to_data(
            Image.fromarray(line), config="--psm 7 -c tessedit_char_whitelist=0123456789",
            output_type=pytesseract.Output.DICT, timeout=2)
    except (OSError, RuntimeError, pytesseract.TesseractError):
        # Its program is missing, failed or took too long: the fallback reads instead.
        return None
    words = [(text.strip(), float(confidence)) for text, confidence in zip(data["text"], data["conf"]) if text.strip()]
    number = "".join(text for text, _ in words)
    if not words or not number.isascii() or not number.isdecimal() or len(number) > MAX_DIGITS:
        return None
    return number, max(0.0, min(TESSERACT_CAP, min(confidence for _, confidence in words) / 100))


def _digit_row(ink: np.ndarray) -> tuple[list[np.ndarray], tuple[int, int, int, int]] | None:
    """The blobs of the tallest row of digits, left to right, with the row's box. None when the row holds a blob
    that is no single digit (touching digits, a smudge): reading the others would give part of the number."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    height = ink.shape[0]
    blobs = [(int(x), int(y), int(w), int(h), int(area), label)
             for label, (x, y, w, h, area) in enumerate(stats[1:count], start=1)
             if h >= 0.15 * height and area >= 0.002 * ink.size]
    digits = [blob for blob in blobs if 0.1 <= blob[2] / blob[3] <= 1.0 and blob[4] >= 0.2 * blob[2] * blob[3]]
    if not digits:
        return None
    tallest = max(digits, key=lambda blob: blob[3])
    size, middle = tallest[3], tallest[1] + tallest[3] / 2
    row = sorted(blob for blob in blobs
                 if 0.75 * size <= blob[3] <= 1.25 * size and abs(blob[1] + blob[3] / 2 - middle) < size / 2)
    if not row or len(row) > MAX_DIGITS or any(blob not in digits for blob in row):
        return None
    box = (min(blob[0] for blob in row), min(blob[1] for blob in row),
           max(blob[0] + blob[2] for blob in row), max(blob[1] + blob[3] for blob in row))
    return [labels[y:y + h, x:x + w] == label for x, y, w, h, _, label in row], box


def _read(gray: np.ndarray, inside: np.ndarray, hull: np.ndarray) -> tuple[str | None, float] | None:
    """(number, score) read on an upright tag, `inside` being its filled outline and `hull` its convex hull; None
    when it is not a tag."""
    values = gray[inside > 0]
    _, split = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark = split.ravel() == 0
    if not dark.any() or dark.all() or values[~dark].mean() - values[dark].mean() < MIN_CONTRAST:
        return None
    # Stay clear of the outline, where shadow and background look like ink.
    core = cv2.erode(inside, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    ink = core & (gray <= values[dark].max())
    if not INK_SHARE[0] <= ink.sum() / max(1, core.sum()) <= INK_SHARE[1]:
        return None
    row = _digit_row(ink)
    if row is None:
        return None
    glyphs, (x1, y1, x2, y2) = row
    if ((hull[y1:y2] > 0) & (inside[y1:y2] == 0)).sum() > NOTCHED * (hull[y1:y2] > 0).sum():
        # The yellow is bitten beside the digits: one of them may have merged with what lies around the tag.
        return None
    rim = core & (cv2.erode(core.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=0) == 0)
    if rim[y1:y2, x1:x2][ink[y1:y2, x1:x2]].any():
        # A digit running into the outline may be cut: part of a number is worse than none.
        return None
    line = np.where(ink[y1:y2, x1:x2], 0, 255).astype(np.uint8)
    reading = _tesseract(cv2.copyMakeBorder(line, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255))
    if reading and len(reading[0]) != len(glyphs):
        # More or fewer digits than blobs: part of the number, or something that is no digit.
        reading = reading[0], min(reading[1], 0.4)
    if reading is None or reading[1] < TRUSTED_SCORE:
        reading = _match_digits(glyphs) or reading
    if reading is None:
        # Several digit-like marks on yellow are a tag that cannot be read; a single one may be anything.
        return (None, 0.2) if len(glyphs) > 1 else None
    number, score = reading
    # A lone digit is too easily a stain.
    return number, round(score * (0.6 if len(number) == 1 else 1.0), 4)


def read_tags(image: Image.Image) -> list[dict]:
    """The ear tags seen in a cow's crop, best first: {"number": str or None, "score": 0-1, "box": [x1, y1, x2, y2]
    in the image's pixels}. Empty when nothing clearly looks like a tag."""
    rgb = np.asarray(image.convert("RGB"))
    mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), HSV_LOW, HSV_HIGH)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if (min(width, height) < MIN_TAG_SIDE or width * height > MAX_TAG_AREA * image.width * image.height
                or not ASPECT[0] <= width / height <= ASPECT[1]):
            continue
        area = cv2.contourArea(contour)
        _, (long, short), angle = cv2.minAreaRect(contour)
        if area >= RECTANGULARITY * long * short and area >= SOLIDITY * cv2.contourArea(cv2.convexHull(contour)):
            # OpenCV's angle convention changed between versions: the tilt is the angle to the nearest upright.
            candidates.append((area, contour, (angle + 45) % 90 - 45))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tags = []
    for _, contour, angle in sorted(candidates, key=lambda item: -item[0])[:MAX_TAGS]:
        x, y, width, height = cv2.boundingRect(contour)
        outline, hull = np.zeros((height, width), dtype=np.uint8), np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(outline, [contour], -1, 255, cv2.FILLED, offset=(-x, -y))
        cv2.drawContours(hull, [cv2.convexHull(contour)], -1, 255, cv2.FILLED, offset=(-x, -y))
        # Set a tilted tag upright.
        turn = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        upright = cv2.warpAffine(gray[y:y + height, x:x + width], turn, (width, height), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
        outline, hull = (cv2.warpAffine(shape, turn, (width, height), flags=cv2.INTER_NEAREST)
                         for shape in (outline, hull))
        left, top, inner_width, inner_height = cv2.boundingRect(outline)
        if not inner_height:
            continue
        scale = READ_HEIGHT / inner_height
        size = (max(1, round(inner_width * scale)), READ_HEIGHT)
        cut = (slice(top, top + inner_height), slice(left, left + inner_width))
        reading = _read(cv2.resize(upright[cut], size, interpolation=cv2.INTER_CUBIC),
                        *(cv2.resize(shape[cut], size, interpolation=cv2.INTER_NEAREST) for shape in (outline, hull)))
        if reading:
            tags.append({"number": reading[0], "score": reading[1], "box": [x, y, x + width, y + height]})
    return sorted(tags, key=lambda tag: (tag["number"] is None, -tag["score"]))


def best_tag(image: Image.Image) -> dict | None:
    """The most readable ear tag in the image, or None."""
    tags = read_tags(image)
    return tags[0] if tags else None
