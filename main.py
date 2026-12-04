# main.py
import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw

from navigator import BrowserNavigator
from orchestrator import CaptchaOrchestrator
from vlm_client import VLMClient

DEBUG_DIR = Path("debug_runs")
DEBUG_DIR.mkdir(exist_ok=True)


def find_weights() -> Path:
    """Cauta automat modelul robust in folderele proiectului."""
    candidates = [
        Path("artifacts_robust/captcha_classifier_robust.pt"),
        Path("artifacts/captcha_classifier_robust.pt"),
        Path("../artifacts_robust/captcha_classifier_robust.pt"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Nu am gasit captcha_classifier_robust.pt in artifacts_robust/ sau artifacts/."
    )


def extract_dom_elements(page) -> list[dict]:
    """Extrage elementele interactive vizibile (inclusiv checkbox-uri, link-uri, butoane, iframe-uri)."""
    js = """
    () => {
      const selectors = 'img, canvas, input, textarea, button, a, label, [role="button"], [role="checkbox"], [role="slider"], iframe';
      const out = [];

      function collectFromDoc(doc, offsetX, offsetY) {
        const nodes = Array.from(doc.querySelectorAll(selectors));
        for (const el of nodes) {
          const r = el.getBoundingClientRect();
          if (r.width < 10 || r.height < 10) continue;
          const x1 = Math.round(r.left + offsetX);
          const y1 = Math.round(r.top + offsetY);
          const x2 = Math.round(r.right + offsetX);
          const y2 = Math.round(r.bottom + offsetY);
          if (x2 < 0 || y2 < 0 || x1 > window.innerWidth || y1 > window.innerHeight) continue;

          out.push({
            tag: el.tagName.toLowerCase(),
            type: el.getAttribute('type') || el.getAttribute('role') || '',
            text: (el.innerText || el.getAttribute('placeholder') || el.getAttribute('aria-label') || el.getAttribute('alt') || '').trim().slice(0, 70),
            bbox: [x1, y1, x2, y2],
            center: [Math.round((x1 + x2) / 2), Math.round((y1 + y2) / 2)]
          });

          if (el.tagName.toLowerCase() === 'iframe') {
            try {
              if (el.contentDocument) collectFromDoc(el.contentDocument, x1, y1);
            } catch (e) {}
          }
        }
      }

      collectFromDoc(document, 0, 0);
      return out.slice(0, 50);
    }
    """
    try:
        return page.evaluate(js)
    except Exception:
        return []


def decide_page_action(
    img: Image.Image,
    page_text: str,
    dom_elements: list[dict],
    history: list[str],
    vlm: VLMClient,
) -> dict:
    """Analizeaza ecranul curent si decide ce actiune trebuie facuta acum."""
    w, h = img.size
    dom_str = json.dumps(dom_elements, ensure_ascii=False)
    hist_str = "\n".join(history[-5:]) if history else "None"

    prompt = (
        f"You are an autonomous web agent trying to pass a CAPTCHA on a webpage ({w}x{h} px).\n"
        f"RECENT ACTIONS:\n{hist_str}\n\n"
        f"VISIBLE PAGE TEXT:\n{page_text[:800]}\n\n"
        f"INTERACTIVE DOM ELEMENTS (bbox=[x1,y1,x2,y2], center=[cx,cy]):\n{dom_str[:2800]}\n\n"
        "Choose ONE next action:\n"
        '- "done": CAPTCHA is already passed (success message, green checkmark with no active challenge, or target page unlocked).\n'
        '- "wait": page or CAPTCHA is currently loading (spinner / blank box).\n'
        '- "click_ui": need to click a UI element first (e.g. cookie popup, "I am not a robot" checkbox, "Start"/"Begin"/"Continue"/"Verify" button, or a CAPTCHA trigger) before a puzzle appears.\n'
        '- "solve_captcha": an actual CAPTCHA puzzle/challenge is visible right now (text image, 3x3 grid, slider, rotation, click-objects, or text question).\n\n'
        "Return ONLY valid JSON with these keys:\n"
        "{\n"
        '  "action": "done" | "wait" | "click_ui" | "solve_captcha",\n'
        '  "reason": "<short>",\n'
        '  "click_point": [x, y] or null,              // required if action=="click_ui"\n'
        '  "is_text_only": true/false,                 // true ONLY for pure-text CAPTCHA with no image\n'
        '  "instruction": "<exact challenge text>",    // required if action=="solve_captcha"\n'
        '  "captcha_bbox": [x1, y1, x2, y2] or null,   // ONLY the image/grid/puzzle box\n'
        '  "input_point": [x, y] or null,              // text input center if typing is needed\n'
        '  "slider_handle": [x, y] or null,            // draggable knob center for slider/rotate\n'
        '  "slider_track_width": <int> or null,        // slider track width in px\n'
        '  "submit_point": [x, y] or null              // Verify/Submit button center\n'
        "}"
    )
    return vlm.ask_image(img, prompt, max_tokens=400)


def save_debug_overlay(
    img: Image.Image,
    step: int,
    bbox: list[int] | None = None,
    clicks: list[tuple[float, float]] | None = None,
    drag_line: tuple[float, float, float, float] | None = None,
) -> None:
    """Salveaza o imagine cu chenarul si click-urile marcate ca sa verifici precizia."""
    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    if bbox:
        draw.rectangle(bbox, outline=(0, 255, 0), width=3)
    if clicks:
        for i, (x, y) in enumerate(clicks, start=1):
            r = 8
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(255, 0, 0), outline=(255, 255, 255), width=2)
            draw.text((x + 10, y - 8), str(i), fill=(255, 0, 0))
    if drag_line:
        x1, y1, x2, y2 = drag_line
        draw.line([(x1, y1), (x2, y2)], fill=(0, 180, 255), width=4)
        draw.ellipse([x1 - 6, y1 - 6, x1 + 6, y1 + 6], fill=(0, 255, 0))
        draw.ellipse([x2 - 6, y2 - 6, x2 + 6, y2 + 6], fill=(255, 0, 0))
    vis.save(DEBUG_DIR / f"step_{step}_overlay.png")


def cell_to_page_xy(cell_idx: int, bbox: list[int]) -> tuple[float, float]:
    """Converteste celula 1..9 dintr-un grid 3x3 in coordonate (x, y) pe pagina."""
    x1, y1, x2, y2 = bbox
    cw = (x2 - x1) / 3.0
    ch = (y2 - y1) / 3.0
    row = (cell_idx - 1) // 3
    col = (cell_idx - 1) % 3
    return x1 + (col + 0.5) * cw, y1 + (row + 0.5) * ch


def execute_captcha_solution(
    nav: BrowserNavigator,
    full_img: Image.Image,
    step: int,
    decision: dict,
    result: dict,
) -> str:
    """Executa click-urile / tastarea / drag-ul pentru CAPTCHA si returneaza un rezumat pentru istoric."""
    agent = result["prediction"]["agent"]
    sol = result["solution"]
    bbox = decision.get("captcha_bbox")
    submit_pt = decision.get("submit_point")

    clicks_log: list[tuple[float, float]] = []
    drag_log = None
    summary = f"solved {result['prediction']['label']} via {agent}"

    if agent in ("normal", "text"):
        answer = str(sol.get("answer", "")).strip()
        if not answer:
            return "failed: empty text answer"
        pt = decision.get("input_point")
        x, y = (float(pt[0]), float(pt[1])) if pt else (None, None)
        if x is not None:
            clicks_log.append((x, y))
        print(f"  [Action] Tastez '{answer}' la {pt}")
        nav.type_text(answer, x=x, y=y, press_enter=(submit_pt is None))
        summary += f" -> typed '{answer}'"

    elif agent == "click" and bbox:
        if "cells" in sol:
            for c in sol["cells"]:
                if isinstance(c, int) and 1 <= c <= 9:
                    clicks_log.append(cell_to_page_xy(c, bbox))
        elif "points" in sol:
            x1, y1 = float(bbox[0]), float(bbox[1])
            for pt in sol["points"]:
                if isinstance(pt, (list, tuple)) and len(pt) == 2:
                    clicks_log.append((x1 + float(pt[0]), y1 + float(pt[1])))

        print(f"  [Action] Click pe {len(clicks_log)} puncte: {[(round(x), round(y)) for x, y in clicks_log]}")
        nav.click_points(clicks_log, delay_ms=300)
        summary += f" -> clicked {len(clicks_log)} targets"

    elif agent == "slider":
        handle = decision.get("slider_handle")
        dx = sol.get("dx")
        if handle and dx is not None:
            sx, sy = float(handle[0]), float(handle[1])
            ex = sx + float(dx)
            drag_log = (sx, sy, ex, sy)
            print(f"  [Action] Drag slider ({sx:.0f}, {sy:.0f}) -> ({ex:.0f}, {sy:.0f})")
            nav.drag(sx, sy, ex, sy)
            summary += f" -> dragged dx={dx}"

    elif agent == "rotate":
        handle = decision.get("slider_handle")
        track_w = decision.get("slider_track_width") or 260
        ratio = sol.get("slider_ratio")
        if ratio is None and "angle_deg" in sol:
            ratio = float(sol["angle_deg"]) / 360.0
        if handle and ratio is not None:
            sx, sy = float(handle[0]), float(handle[1])
            ex = sx + float(ratio) * float(track_w)
            drag_log = (sx, sy, ex, sy)
            print(f"  [Action] Drag rotate ({sx:.0f}, {sy:.0f}) -> ({ex:.0f}, {sy:.0f})")
            nav.drag(sx, sy, ex, sy)
            summary += f" -> rotated ratio={ratio:.2f}"

    if submit_pt and len(submit_pt) == 2:
        sx, sy = float(submit_pt[0]), float(submit_pt[1])
        clicks_log.append((sx, sy))
        print(f"  [Action] Click Submit/Verify la ({sx:.0f}, {sy:.0f})")
        nav.click(sx, sy, delay_ms=800)

    save_debug_overlay(full_img, step, bbox=bbox, clicks=clicks_log, drag_line=drag_log)
    return summary


def run_agent(url: str, max_steps: int = 10, headless: bool = False) -> bool:
    weights_path = find_weights()
    print(f"[*] Incarc clasificatorul din: {weights_path}")
    orch = CaptchaOrchestrator(weights_path=weights_path)
    nav = BrowserNavigator(headless=headless)
    nav.start()

    history: list[str] = []
    try:
        print(f"[*] Deschid URL: {url}")
        nav.goto(url, wait_ms=2000)

        for step in range(1, max_steps + 1):
            print(f"\n================ PASUL {step}/{max_steps} ================")
            full_img = nav.screenshot(DEBUG_DIR / f"step_{step}_raw.png")
            page_text = nav.get_page_text()
            dom_elements = extract_dom_elements(nav.page)

            decision = decide_page_action(full_img, page_text, dom_elements, history, orch.vlm)
            action = str(decision.get("action", "")).lower()
            print(f"  [Decizie] {action} | motiv: {decision.get('reason')}")

            if action == "done":
                print("[+] Agentul a trecut de CAPTCHA!")
                return True

            if action == "wait":
                nav.page.wait_for_timeout(2000)
                history.append(f"Step {step}: waited for loading")
                continue

            if action == "click_ui":
                pt = decision.get("click_point")
                if pt and len(pt) == 2:
                    x, y = float(pt[0]), float(pt[1])
                    print(f"  [Action] Click UI la ({x:.0f}, {y:.0f})")
                    save_debug_overlay(full_img, step, clicks=[(x, y)])
                    nav.click(x, y, delay_ms=1200)
                    history.append(f"Step {step}: clicked UI at ({int(x)}, {int(y)}) - {decision.get('reason')}")
                else:
                    history.append(f"Step {step}: click_ui without coordinates")
                continue

            if action == "solve_captcha":
                captcha_img = None
                bbox = decision.get("captcha_bbox")
                if not decision.get("is_text_only", False) and bbox and len(bbox) == 4:
                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(full_img.width, x2), min(full_img.height, y2)
                    if x2 > x1 + 10 and y2 > y1 + 10:
                        captcha_img = full_img.crop((x1, y1, x2, y2))
                        captcha_img.save(DEBUG_DIR / f"step_{step}_crop.png")

                result = orch.dispatch(
                    img=captcha_img,
                    instruction=decision.get("instruction", ""),
                    page_text=page_text,
                )
                print("  [Predict]", result["prediction"])
                print("  [Solve]  ", result["solution"])

                summary = execute_captcha_solution(nav, full_img, step, decision, result)
                history.append(f"Step {step}: {summary}")
                nav.page.wait_for_timeout(1500)
                continue

            print("  [!] Actiune necunoscuta:", decision)
            nav.page.wait_for_timeout(1000)

        print("[-] S-a atins numarul maxim de pasi fara confirmare 'done'.")
        return False
    finally:
        input("\nApasa Enter pentru a inchide browserul...")
        nav.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Utilizare: python main.py "https://link-ul-cu-captcha"')
        sys.exit(1)
    run_agent(sys.argv[1])