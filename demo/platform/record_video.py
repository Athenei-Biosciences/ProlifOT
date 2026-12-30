"""Record a walkthrough of the ATHENEI platform demo page."""
import asyncio, pathlib, re
from playwright.async_api import async_playwright

PAGE = (pathlib.Path(__file__).parent / "index.html").resolve().as_uri()
FONTS = pathlib.Path("node_modules/@fontsource")  # npm i @fontsource/ibm-plex-mono @fontsource/cormorant-garamond
W, H = 1440, 900

CAPTION_JS = """
(t) => {
  let c = document.getElementById('cap');
  if (!c) {
    c = document.createElement('div'); c.id = 'cap';
    c.style.cssText = 'position:fixed;left:50%;bottom:34px;transform:translateX(-50%);width:max-content;max-width:1060px;padding:14px 22px;background:rgba(29,18,24,.92);color:#fff;font:500 19px/1.45 "IBM Plex Mono",monospace;letter-spacing:.01em;text-align:center;z-index:99;pointer-events:none;transition:opacity .35s;border-radius:2px';
    document.body.appendChild(c);
  }
  c.style.opacity = t ? 1 : 0; if (t) c.innerHTML = t;
}
"""
CARD_JS = """
(html) => {
  const d = document.createElement('div');
  d.style.cssText = 'position:fixed;inset:0;background:#fff;z-index:100;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:22px;opacity:0;transition:opacity .6s';
  d.innerHTML = html; document.body.appendChild(d); requestAnimationFrame(()=>d.style.opacity=1);
}
"""
TITLE = """<div style="font:500 13px 'IBM Plex Mono';letter-spacing:.3em;color:#b5325e">ATHENEI</div>
<div style="font:500 64px/1.1 'Cormorant Garamond',serif;color:#1d1218;text-align:center;max-width:900px">Know a bioreactor run will fail<br>before it does.</div>"""
END = """<div style="font:500 13px 'IBM Plex Mono';letter-spacing:.3em;color:#b5325e">ATHENEI</div>
<div style="font:500 52px/1.15 'Cormorant Garamond',serif;color:#1d1218;text-align:center">Forecasting cell growth with optimal transport</div>
<div style="font:400 18px 'IBM Plex Mono';color:#1d1218;margin-top:10px"><span style="background:#f8edf1;color:#b5325e;padding:4px 10px">pip install atheneiot</span>&nbsp;&nbsp;<span style="background:#f8edf1;color:#b5325e;padding:4px 10px">pip install prolifot</span></div>
<div style="font:400 15px 'IBM Plex Mono';color:#7a6a71">athenei.framer.website · simulated runs, real models</div>"""


async def route_fonts(route):
    m = re.search(r"@fontsource/([^@/]+)@5/(.+)$", route.request.url)
    p = FONTS / m.group(1) / m.group(2)
    ctype = "text/css" if p.suffix == ".css" else "font/woff2"
    await route.fulfill(body=p.read_bytes(), content_type=ctype)


async def main(shots_only=False):
    async with async_playwright() as p:
        b = await p.chromium.launch()
        kw = {} if shots_only else {"record_video_dir": "raw", "record_video_size": {"width": W, "height": H}}
        ctx = await b.new_context(viewport={"width": W, "height": H}, **kw)
        await ctx.route("https://cdn.jsdelivr.net/**", route_fonts)
        pg = await ctx.new_page()
        await pg.goto(PAGE); await pg.wait_for_timeout(600)
        cap = lambda t: pg.evaluate(CAPTION_JS, t)
        n = [0]
        async def hold(ms):
            if shots_only:
                n[0] += 1; await pg.screenshot(path=f"shot{n[0]}.jpg", quality=92, type="jpeg")
            else:
                await pg.wait_for_timeout(ms)

        await cap("")
        await pg.evaluate(CARD_JS, TITLE); await pg.wait_for_timeout(700); await hold(3000)
        await pg.evaluate("document.querySelectorAll('body>div').forEach(d=>{if(d.style.zIndex==='100')d.remove()})")
        await pg.click(".nav li:nth-child(1)")
        await cap("ATHENEI forecasts every bioreactor run from its first six days of measurements."); await hold(5000)
        await pg.click(".nav li:nth-child(4)"); await pg.click("#list li:nth-child(1)")
        await cap("This run is on day 6. ProlifOT sees glucose running out around day 7.7,<br>so the run will miss its harvest target."); await hold(6500)
        await cap("The team finds out six days before harvest, not at the end."); await hold(4500)
        await pg.click(".nav li:nth-child(6)"); await pg.wait_for_timeout(200)
        await pg.fill("#slider", "0"); await pg.dispatch_event("#slider", "input")
        await cap("AtheneiOT reconstructs how the cell population moves between measurements."); await pg.wait_for_timeout(300)
        await pg.click("#play"); await hold(9500)
        if (await pg.inner_text("#play")) == "Pause": await pg.click("#play")
        await pg.click(".nav li:nth-child(4)"); await pg.click("#list li:nth-child(3)")
        await cap("On a finished run, the forecast made on day 6 (red) sits on what actually happened (dotted)."); await hold(6500)
        await pg.click(".nav li:nth-child(3)")
        await cap("Each media formulation is linked to the forecast for its run."); await hold(5500)
        await cap("")
        await pg.evaluate(CARD_JS, END); await pg.wait_for_timeout(700); await hold(4500)
        await ctx.close(); await b.close()

if __name__ == "__main__":
    import sys
    asyncio.run(main(shots_only="--shots" in sys.argv))
