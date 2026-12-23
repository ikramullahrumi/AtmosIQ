"""Capture and check the dashboard in a real Chromium browser."""

import argparse
import json
from pathlib import Path
from time import monotonic

from playwright.sync_api import sync_playwright

VIEWS = (
    ("Overview", "Lahore overview"),
    ("Forecast intelligence", "Forecast intelligence"),
    ("Alerts & reports", "Alerts and reports"),
    ("Historical analysis", "Historical analysis and model evaluation"),
    ("Agent activity", "Agent activity and system monitoring"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--channel")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        page = browser.new_page(viewport={"width": 1440, "height": 1040})
        started = monotonic()
        page.goto(args.url)
        page.get_by_role("heading", name="Lahore overview").wait_for()
        page.get_by_text("The live publication could not be loaded.").wait_for()
        measurements = {"overview_ready_ms": round((monotonic() - started) * 1000), "views": []}
        page.screenshot(path=args.output / "desktop-unavailable.png", full_page=True)
        page.get_by_text("Demonstration", exact=True).click()
        for index, (navigation, heading) in enumerate(VIEWS):
            if index:
                page.get_by_role("link", name=navigation, exact=True).press("Enter")
            page.get_by_role("heading", name=heading, exact=True).wait_for()
            if index == 0:
                page.get_by_text("Demonstration mode", exact=False).wait_for()
                page.locator(".js-plotly-plot").first.wait_for()
            if index == 1:
                page.get_by_role("combobox").click()
                page.get_by_role("option", name="Wind direction").click()
                page.get_by_text("Clockwise bearing from north.", exact=False).wait_for()
            if index == 3:
                page.get_by_role("heading", name="Monthly profile").wait_for()
                page.screenshot(path=args.output / "desktop-history.png", full_page=True)
                page.get_by_role("tab", name="Model evaluation").click()
                page.get_by_role("heading", name="+24 hours").wait_for()
                page.screenshot(path=args.output / "desktop-evaluation.png", full_page=True)
                page.get_by_role("tab", name="Explainability").click()
                page.get_by_text("Verified TreeSHAP", exact=False).wait_for()
                page.get_by_text("LSTM attribution is unavailable.", exact=False).wait_for()
            if index == 4:
                page.get_by_role("tab", name="LLM activity").click()
                page.get_by_text("Failed wording attempts", exact=False).wait_for()
            assert page.get_by_test_id("stException").count() == 0
            measurements["views"].append(heading)
            page.screenshot(path=args.output / f"desktop-{index + 1}.png", full_page=True)
        narrow = browser.new_page(viewport={"width": 390, "height": 844})
        narrow.goto(f"{args.url}?data=demo")
        narrow.get_by_role("heading", name="Lahore overview").wait_for()
        narrow.get_by_text("Demonstration mode", exact=False).wait_for()
        narrow.locator(".js-plotly-plot").first.wait_for()
        width = narrow.locator("body").evaluate("element => element.scrollWidth")
        assert width <= 390
        measurements["narrow_body_width"] = width
        assert narrow.get_by_test_id("stException").count() == 0
        narrow.screenshot(path=args.output / "narrow-overview.png", full_page=True)
        narrow.get_by_role("heading", name="Next 24 hours").scroll_into_view_if_needed()
        narrow.screenshot(path=args.output / "narrow-forecast.png", full_page=True)
        browser.close()
    (args.output / "browser-results.json").write_text(json.dumps(measurements, indent=2))


if __name__ == "__main__":
    main()
