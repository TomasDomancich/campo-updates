#!/usr/bin/env python3
"""
Compositor de escenas de El Campo · Luna (por capas).

  fondo del momento (1920x1080, fijo)  +  objetos PNG  +  personajes PNG  ->  escena final JPG

Uso:
  python3 componer.py escena.json salida.jpg

escena.json:
{
  "momento": "tarde",                       # fondo: fondos/<momento>.jpg
  "capas": [                                # en orden de dibujo (atrás -> adelante)
    {"png": "objetos/tronco.png", "x": 1180, "y": 700, "alto": 120, "sombra": 1.0},
    {"png": "personajes/luna_sentada.png", "x": 1300, "y": 690, "alto": 150, "espejo": false}
  ]
}
x, y = punto de apoyo (centro de la base del objeto, donde toca el pasto), en píxeles del fondo.
alto = alto final en píxeles. sombra = intensidad de la sombra de contacto (0 = sin sombra).

Cada capa se tiñe con la luz del momento: se toma el color promedio del fondo alrededor del
punto de apoyo y se ajusta el balance y el brillo del PNG para que no parezca "pegado".
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent

# Luz de cada momento: (ganancia de brillo, tinte RGB multiplicativo, dirección de la sombra en x)
LUZ = {
    "amanecer":  (0.92, (1.04, 0.95, 1.02), -1),
    "manana":    (1.00, (1.00, 1.00, 1.00), -1),
    "mediodia":  (1.03, (1.00, 1.00, 0.98),  0),
    "tarde":     (1.00, (1.06, 0.98, 0.88), -1),
    "atardecer": (0.85, (1.12, 0.90, 0.78), -1),
    "hora_azul": (0.55, (0.80, 0.88, 1.15),  0),
    "noche":     (0.42, (0.78, 0.86, 1.18),  0),
    "madrugada": (0.36, (0.80, 0.86, 1.12),  0),
}


def cargar_rgba(p: Path) -> np.ndarray:
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise SystemExit(f"No pude abrir {p}")
    if im.shape[2] == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
    return im


def teñir(sprite: np.ndarray, fondo: np.ndarray, x: int, y: int, momento: str) -> np.ndarray:
    gan, tinte, _ = LUZ.get(momento, LUZ["tarde"])
    h, w = fondo.shape[:2]
    # Color ambiente alrededor del apoyo (una franja de pasto y aire), para ajustar el sprite.
    x0, x1 = max(0, x - 120), min(w, x + 120)
    y0, y1 = max(0, y - 160), min(h, y + 20)
    amb = fondo[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32).mean(0)  # BGR
    ref = np.array([110, 140, 150], np.float32)                            # ambiente "neutro" de tarde
    corr = np.clip(amb / ref, 0.55, 1.35) ** 0.35                          # corrección suave
    mult = np.array(tinte[::-1], np.float32) * gan * corr                   # BGR
    s = sprite.copy()
    rgb = s[..., :3].astype(np.float32) * mult
    s[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return s


def sombra(fondo: np.ndarray, x: int, y: int, ancho: int, fuerza: float, momento: str):
    if fuerza <= 0:
        return
    _, _, dx = LUZ.get(momento, LUZ["tarde"])
    h, w = fondo.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cx = int(x + dx * ancho * 0.18)
    cv2.ellipse(m, (cx, y), (max(4, int(ancho * 0.48)), max(3, int(ancho * 0.11))), 0, 0, 360, 255, -1, cv2.LINE_AA)
    k = max(3, int(ancho * 0.12)) | 1
    m = cv2.GaussianBlur(m, (k, k), 0)
    a = (m.astype(np.float32) / 255.0) * 0.42 * fuerza
    fondo[:] = (fondo.astype(np.float32) * (1 - a[..., None] * 0.85)).astype(np.uint8)


def pegar(fondo: np.ndarray, sprite: np.ndarray, x: int, y: int):
    sh, sw = sprite.shape[:2]
    x0, y0 = x - sw // 2, y - sh
    h, w = fondo.shape[:2]
    ax0, ay0 = max(0, x0), max(0, y0)
    ax1, ay1 = min(w, x0 + sw), min(h, y0 + sh)
    if ax1 <= ax0 or ay1 <= ay0:
        return
    sp = sprite[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    a = sp[..., 3:4].astype(np.float32) / 255.0
    zona = fondo[ay0:ay1, ax0:ax1].astype(np.float32)
    fondo[ay0:ay1, ax0:ax1] = (zona * (1 - a) + sp[..., :3].astype(np.float32) * a).astype(np.uint8)


def componer(escena: dict, base: Path = AQUI) -> np.ndarray:
    momento = escena["momento"]
    fondo = cv2.imread(str(base / "fondos" / f"{momento}.jpg"))
    if fondo is None:
        raise SystemExit(f"Falta el fondo fondos/{momento}.jpg")
    for c in escena.get("capas", []):
        sp = cargar_rgba(base / c["png"])
        # Recortar el borde transparente para que "alto" sea el alto real del objeto.
        ys, xs = np.where(sp[..., 3] > 8)
        sp = sp[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        alto = int(c["alto"])
        ancho = max(1, int(sp.shape[1] * alto / sp.shape[0]))
        sp = cv2.resize(sp, (ancho, alto), interpolation=cv2.INTER_AREA)
        if c.get("espejo"):
            sp = cv2.flip(sp, 1)
        x, y = int(c["x"]), int(c["y"])
        sombra(fondo, x, y, ancho, float(c.get("sombra", 1.0)), momento)
        pegar(fondo, teñir(sp, fondo, x, y, momento), x, y)
    return fondo


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    esc = json.loads(Path(sys.argv[1]).read_text())
    out = componer(esc, Path(sys.argv[1]).resolve().parent if (Path(sys.argv[1]).resolve().parent / "fondos").exists() else AQUI)
    cv2.imwrite(sys.argv[2], out, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print("ok", sys.argv[2])
