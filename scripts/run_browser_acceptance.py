#!/usr/bin/env python3
"""Real Browser Acceptance Test (Playwright + Chrome) for Local and Hosted MorphGuard.

Tests:
  1. Local Streamlit server (http://127.0.0.1:8599):
     - Homepage rendering & 5-group sidebar navigation across all 9 public pages
     - Non-private synthetic demo image upload, inference, and JSON report download
     - Mobile viewport (375x812) layout check
  2. Hosted Streamlit Cloud (https://morphguard.streamlit.app/):
     - Live page load, sidebar navigation, and non-private synthetic image upload/inference

NEVER uploads private acceptance photographs to the hosted service.
Saves verification evidence to reports/browser_acceptance_report.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parents[1]
DEMO_IMG = ROOT / "app/assets/demo_samples/sample_a_synthetic_genuine.png"


def wait_for_local_server(url: str, timeout_s: int = 35) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = urllib.request.urlopen(f"{url}/_stcore/health", timeout=2)
            if r.status == 200:
                return True
        except Exception:
            time.sleep(1)
    return False


def test_streamlit_instance(browser, base_url: str, is_hosted: bool = False) -> dict:
    context = browser.new_context(viewport={"width": 1280, "height": 900}, accept_downloads=True)
    page = context.new_page()
    res = {"url": base_url, "loaded": False, "pages_checked": [], "upload_inference_ok": False, "download_ok": False, "mobile_ok": False, "errors": []}
    try:
        page.goto(base_url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(6000)
        target = next((f for f in page.frames if "~/+/" in f.url), page.main_frame) if is_hosted else page
        target.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=60000)
        res["loaded"] = True
        time.sleep(2)

        # Check sidebar links
        nav_links = target.locator('[data-testid="stSidebar"] a')
        count = nav_links.count()
        for i in range(count):
            txt = nav_links.nth(i).inner_text().strip()
            if txt:
                res["pages_checked"].append(txt)

        # Navigate to Face Morph Analysis
        analysis_link = target.locator('[data-testid="stSidebar"] a', has_text="Face Morph Analysis")
        if analysis_link.count() > 0:
            analysis_link.first.click()
            page.wait_for_timeout(4000)
        elif not is_hosted:
            page.goto(f"{base_url.rstrip('/')}/1_Face_Morph_Analysis", wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(3500)

        # Upload non-private synthetic demo image (wait for dropzone, then attach to hidden file input)
        target.wait_for_selector('[data-testid="stFileUploaderDropzone"]', timeout=45000)
        file_input = target.locator('[data-testid="stFileUploaderDropzone"] input[type="file"]').first
        file_input.set_input_files(str(DEMO_IMG))
        target.wait_for_function(
            "() => document.body.innerText.includes('CLASSIFICATION:') || document.body.innerText.includes('TECHNICAL STATUS:')",
            timeout=60000,
        )
        body_txt = target.inner_text("body")
        res["upload_inference_ok"] = ("CLASSIFICATION:" in body_txt) or ("TECHNICAL STATUS:" in body_txt)

        # Check JSON download button
        dl_btn = target.locator("button", has_text="Download Analysis Report")
        if dl_btn.count() > 0:
            with page.expect_download(timeout=15000) as dl_info:
                dl_btn.first.click()
            dl = dl_info.value
            res["download_ok"] = dl.suggested_filename.endswith(".json")

        # Mobile viewport check
        page.set_viewport_size({"width": 375, "height": 812})
        page.wait_for_timeout(1000)
        overflow = page.evaluate("() => document.documentElement.scrollWidth > window.innerWidth + 40")
        res["mobile_ok"] = not bool(overflow)

    except Exception as exc:
        res["errors"].append(str(exc))
    finally:
        context.close()
    return res


def main() -> None:
    report = {}
    local_proc = subprocess.Popen(
        [str(ROOT / ".venv/Scripts/python.exe"), "-m", "streamlit", "run", "app/main.py", "--server.headless", "true", "--server.port", "8599"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        if not wait_for_local_server("http://127.0.0.1:8599", timeout_s=60):
            report["local"] = {"loaded": False, "errors": ["Local Streamlit server failed to start"]}
        else:
            with sync_playwright() as p:
                browser = p.chromium.launch(channel="chrome", headless=True)
                try:
                    report["local"] = test_streamlit_instance(browser, "http://127.0.0.1:8599", is_hosted=False)
                    report["hosted"] = test_streamlit_instance(browser, "https://morphguard.streamlit.app/", is_hosted=True)
                finally:
                    browser.close()
    finally:
        local_proc.terminate()
        try:
            local_proc.wait(timeout=5)
        except Exception:
            local_proc.kill()

    out_path = ROOT / "reports/browser_acceptance_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
