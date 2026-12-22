# TVA Loki ID Card — Parametric 3D CAD Model

Parametric double-sided multi-color 3D CAD design of Loki's **Time Variance Authority (TVA)** ID card, built in Python with **Build123d / OpenCASCADE**.

![TVA Loki ID Card Front & Back Preview](docs/tva_loki_card_front_back_preview.png)

## Features & Dimensions
- **Standard CR80 Portrait Size:** `54.0 × 85.6 × 2.60 mm` (`3.2 mm` corner radius)
- **Multi-Layer Tactile Relief Stack:**
  - **Matte-Black Core:** `1.80 mm` thick (`Z: -0.90` to `+0.90 mm`) with a **`27.6 × 36.0 mm`** recessed portrait photo pocket (`0.80 mm` into the core / `1.20 mm` below front relief)
  - **Front Copper-Orange Relief (`+0.40 mm`):** Merged header plaque (`TIME VARIANCE AUTHORITY`), ID strip (`414-620701-401220`) with flanking circuit traces, connected `TVA` emblem, 3-cluster split-rectangle portrait triangles, and straight lower bars with center pillar
  - **Back Copper-Orange Relief (`+0.40 mm`):** 100% pure-vector 5-strand **Yggdrasil / Sacred Timeline circuit tree** with tapered branches, vertical crown shoots, circular timeline nodes, rectilinear PCB roots, 3-line corner diagonals, and top-right constellation glyph

## Project Structure
```text
tva-loki-card/
├── tva_loki_card.py                         # Parametric Build123d CAD source
├── exports/
│   ├── tva_loki_card.step                   # Color-coded multi-body B-Rep STEP
│   ├── tva_loki_card.stl                    # Full watertight double-sided STL
│   ├── tva_loki_card_multicolor.3mf         # Full double-sided multi-color 3MF (AMS/MMU)
│   ├── tva_loki_card_front_half_faceup.3mf  # Face-up front half (zero-support FDM)
│   ├── tva_loki_card_front_half_faceup.stl
│   ├── tva_loki_card_back_half_faceup.3mf   # Face-up back half (zero-support FDM)
│   └── tva_loki_card_back_half_faceup.stl
└── docs/
    ├── tva_loki_card_front_back_preview.png
    ├── tva_loki_card_views.png
    └── tva_loki_card_section_views.png
```

## 3D Printing Tips
- **Best Surface Quality (Zero Supports):** Print `exports/tva_loki_card_front_half_faceup.3mf` and `exports/tva_loki_card_back_half_faceup.3mf` flat on the build plate at `0.10 mm` or `0.20 mm` layer height, swap from matte black to copper/orange PLA at `Z = 0.90 mm`, and bond the flat backs together.
- **Fine Details:** Enable the **Arachne** wall generator for a `0.4 mm` nozzle, or use a `0.2 mm` nozzle / resin printer for razor-sharp lettering and fine circuit traces.
- **Customizing Text / Dimensions:** Edit `HEADER_TEXT`, `ID_TEXT`, `RELIEF_H`, `FINE_LINE_W`, or `PHOTO_W` / `PHOTO_H` at the top of `tva_loki_card.py`.
