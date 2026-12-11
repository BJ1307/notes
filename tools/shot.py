"""把本地渲染好的页面某一节截图，检查公式排版。用法：python3 tools/shot.py <页面目录名> <小节标题里的文字> <输出.png> [高度]"""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

slug, text, out = sys.argv[1], sys.argv[2], sys.argv[3]
height = int(sys.argv[4]) if len(sys.argv) > 4 else 1400
page_path = Path(__file__).resolve().parent.parent / "docs" / "problems" / slug / "index.html"
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
    pg = b.new_page(viewport={"width": 1000, "height": height})
    pg.goto(page_path.as_uri())
    pg.wait_for_timeout(1500)
    h = pg.locator(f"h2:has-text('{text}'), h3:has-text('{text}')").first
    h.scroll_into_view_if_needed()
    y = pg.evaluate("el => el.getBoundingClientRect().top + window.scrollY", h.element_handle())
    pg.evaluate(f"window.scrollTo(0, {y} - 20)")
    pg.wait_for_timeout(300)
    pg.screenshot(path=out)
    b.close()
