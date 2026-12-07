#!/usr/bin/env python3
"""Bundle viewer/index.html with the model into one self-contained HTML file.

The repo viewer fetches ../models/sotai5.glb, which needs a local web server.
This script inlines the GLB and the shade texture as base64 so the page opens
from anywhere (double-click, file share, artifact hosting). three.js itself is
still loaded from the CDN named in the page's import map.

    python3 tools/make_standalone.py [output.html]
"""
import base64
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARK = '<script type="importmap">'


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'dist', 'sotai5_viewer.html')
    with open(os.path.join(ROOT, 'viewer', 'index.html'), encoding='utf-8') as f:
        html = f.read()
    if html.count(MARK) != 1:
        raise SystemExit('viewer/index.html: import map marker not found exactly once')
    with open(os.path.join(ROOT, 'models', 'sotai5.glb'), 'rb') as f:
        glb = base64.b64encode(f.read()).decode('ascii')
    with open(os.path.join(ROOT, 'models', 'sotai5_shade.png'), 'rb') as f:
        shade = 'data:image/png;base64,' + base64.b64encode(f.read()).decode('ascii')
    embed = '<script>window.SOTAI_EMBED = %s;</script>\n' % json.dumps({'glb': glb, 'shade': shade})
    html = html.replace(MARK, embed + MARK)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        f.write(html)
    print('wrote %s (%.0f kB)' % (out, os.path.getsize(out) / 1024))


if __name__ == '__main__':
    main()
