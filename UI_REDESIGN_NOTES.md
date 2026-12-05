# UI redesign notes

This revision changes only the Streamlit presentation layer and tab order.

New tab order:
1. Dashboard topik
2. Evaluasi
3. Prediksi teks
4. Upload file
5. Tentang

Visual changes: soft dark navy background, muted purple and dusty-pink accents, soft teal/steel-blue support colors, restrained gradients, rounded panels, and softer tab/metric styling.

No preprocessing, language detection, feature extraction, modeling, prediction, or evaluation logic was intentionally changed. The original source files, notebooks, models, data resources, and results are retained.


## Update: Full dark background and illustrated Miami sidebar
- Main app background now uses a generated Miami sunset skyline with a strong dark overlay for readability.
- Sidebar uses the same sunset artwork with a darker overlay and crop.
- Streamlit native theme is set to dark so native widgets/tables avoid white surfaces.
- Altair chart theme now uses dark card backgrounds and muted axis/grid colors.
- Existing evaluation PNGs are rendered from dark-themed visual copies in `assets/dark_figures/`; original files in `results/figures/` remain unchanged.
- No preprocessing, feature extraction, modeling, prediction, metric calculation, or evaluation data was changed.
