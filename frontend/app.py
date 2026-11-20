"""
frontend/app.py — hosts the GRADE and RoB2 Gradio frontends in one process.

  /        landing page with links to both assistants
  /grade   GRADE assistant   (grade_ui.py)
  /rob2    RoB2 assistant    (rob2_ui.py)

Both UIs are independent apps that only talk to the backend over HTTP (BACKEND_URL);
they are co-hosted so a single Hugging Face Space serves them.

Run:
  BACKEND_URL=http://localhost:8000 python frontend/app.py
Each UI can also run alone: python frontend/grade_ui.py  /  python frontend/rob2_ui.py
"""

import os

import gradio as gr
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from grade_ui import demo as grade_demo
from rob2_ui import demo as rob2_demo

# ZeroGPU Spaces refuse to start without a @spaces.GPU function; this app is CPU-only.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return None
except ImportError:
    pass

LANDING = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Evidence-Based Medicine Assistants</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:system-ui,sans-serif;max-width:640px;margin:15vh auto;padding:0 16px;text-align:center}
a.card{display:block;margin:16px 0;padding:20px;border:1px solid #ccc;border-radius:12px;
text-decoration:none;color:inherit;font-size:1.2rem}
a.card:hover{background:#f3f4f6}
small{display:block;color:#666;font-size:.9rem;margin-top:6px}
</style></head><body>
<h1>Evidence-Based Medicine Assistants</h1>
<p>Answers grounded strictly in official methodology documentation.</p>
<a class="card" href="grade/">📗 GRADE Methodology
<small>Certainty of evidence, rating domains, evidence profiles</small></a>
<a class="card" href="rob2/">📘 RoB2 Tool
<small>Cochrane Risk of Bias 2.0 for randomised trials</small></a>
</body></html>"""

app = FastAPI()


@app.get("/", response_class=HTMLResponse)
def landing():
    return LANDING


app = gr.mount_gradio_app(app, grade_demo, path="/grade", ssr_mode=False)
app = gr.mount_gradio_app(app, rob2_demo, path="/rob2", ssr_mode=False)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
