"""
Assemble ../index.html from template.html + data/bundle.json.

    python build_site.py          # self-contained: D3 and fonts embedded, works offline
    python build_site.py --cdn    # smaller file: loads D3 and fonts from the internet

Standard library only; no pip install needed for this step.
"""
import argparse, base64, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--cdn', action='store_true', help='load D3 and fonts from CDNs instead of embedding them')
ap.add_argument('--out', default=str(HERE.parent / 'index.html'))
args = ap.parse_args()

html = (HERE / 'template.html').read_text(encoding='utf-8')
data = (HERE / 'data' / 'bundle.json').read_text(encoding='utf-8')

# The data sits inside <script type="application/json">, so "</" must be escaped.
html = html.replace('__DATA__', data.replace('</', '<\\/'))

if not args.cdn:
    # 1. D3: replace the CDN <script src> with the vendored copy.
    d3 = (HERE / 'vendor' / 'd3.min.js').read_text(encoding='utf-8')
    html, n = re.subn(r'<script src="https://cdnjs\.cloudflare\.com/ajax/libs/d3/[^"]+"></script>',
                      lambda m: '<script>/* d3 v7.9.0, ISC license, see src/vendor/LICENSE-d3.txt */\n' + d3 + '\n</script>', html)
    assert n == 1, 'D3 script tag not found in template'
    # 2. Fonts: replace the Google Fonts <link> tags with embedded @font-face rules.
    faces = []
    for fam, weights in (('Fraunces', (600, 800)), ('Figtree', (400, 600, 700, 800))):
        for w in weights:
            f = HERE / 'vendor' / 'fonts' / f'{fam.lower()}-latin-{w}-normal.woff2'
            b64 = base64.b64encode(f.read_bytes()).decode()
            faces.append(f"@font-face{{font-family:'{fam}';font-style:normal;font-weight:{w};font-display:swap;"
                         f"src:url(data:font/woff2;base64,{b64}) format('woff2')}}")
    html, n = re.subn(r'<link rel="preconnect"[^>]*>\s*<link rel="preconnect"[^>]*>\s*<link href="https://fonts\.googleapis\.com[^>]*>',
                      lambda m: '<style>/* Fraunces & Figtree, SIL Open Font License, see src/vendor/fonts */\n' + '\n'.join(faces) + '\n</style>', html)
    assert n == 1, 'Google Fonts links not found in template'

Path(args.out).write_text(html, encoding='utf-8')
print(f'wrote {args.out}  ({Path(args.out).stat().st_size/1e6:.2f} MB, {"CDN" if args.cdn else "self-contained"})')
