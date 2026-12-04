# main.py
import json
import re
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from navigator import BrowserNavigator
from orchestrator import CaptchaOrchestrator
from vlm_client import VLMClient

DEBUG_DIR = Path("debug_runs")
DEBUG_DIR.mkdir(exist_ok=True)


def find_weights() -> Path:
    candidates = [
        Path("artifacts_robust/captcha_classifier_robust.pt"),
        Path("artifacts/captcha_classifier_robust.pt"),
        Path("../artifacts_robust/captcha_classifier_robust.pt"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Nu am gasit captcha_classifier_robust.pt.")


def extract_dom_elements(page) -> list[dict]:
    """Extrage elementele interactive vizibile (cu coordonate exacte in viewport)."""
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


def find_text_input(dom_elements: list[dict]) -> dict | None:
    """Primul camp de text vizibil din pagina (semn ca raspunsul CAPTCHA se tasteaza)."""
    for el in dom_elements:
        if el.get("tag") == "textarea" or (
            el.get("tag") == "input" and (el.get("type") or "text").lower() in ("text", "search")
        ):
            return el
    return None


def find_submit_button(dom_elements: list[dict]) -> dict | None:
    for el in dom_elements:
        if (el.get("tag") == "button" or el.get("type") in ("button", "submit")) and re.fullmatch(
            r"(verify|submit|check)", el.get("text", "").strip(), re.I
        ):
            return el
    return None


def locate_text_captcha(
    dom_elements: list[dict], text_input: dict, submit: dict | None, vlm_bbox: list | None
) -> list[int]:
    """Zona imaginii de deasupra campului de text: din DOM, altfel bbox-ul VLM daca e plauzibil, altfel geometric."""
    ix1, iy1, ix2, _ = text_input["bbox"]
    right = max(ix2, submit["bbox"][2]) if submit else ix2
    images = [
        el["bbox"] for el in dom_elements
        if el["tag"] in ("img", "canvas")
        and el["bbox"][2] - el["bbox"][0] >= 100 and el["bbox"][3] - el["bbox"][1] >= 40
        and el["bbox"][3] <= iy1 + 5 and el["bbox"][0] < right and el["bbox"][2] > ix1
    ]
    if images:
        return max(images, key=lambda b: b[3])  # cea mai apropiata de camp

    width = right - ix1
    if vlm_bbox and len(vlm_bbox) == 4:
        x1, y1, x2, y2 = [int(v) for v in vlm_bbox]
        if y2 <= iy1 + 5 and y2 - y1 >= 60 and x1 <= ix1 + 0.1 * width and x2 >= right - 0.1 * width:
            return [x1, y1, x2, y2]
    bottom = iy1 - 8
    return [ix1, max(0, int(bottom - 0.375 * width)), right, bottom]


def get_level(page_text: str) -> str:
    m = re.search(r"level\s*\d+", page_text, re.I)
    return re.sub(r"\s+", " ", m.group(0)).lower() if m else ""


def same_captcha(before: Image.Image, after: Image.Image, min_corr: float = 0.85) -> bool:
    """True daca cele doua decupaje arata acelasi CAPTCHA (tolerant la mici animatii/miscari)."""
    a = np.asarray(before.convert("L").resize((64, 24)), dtype=np.float32).ravel()
    b = np.asarray(after.convert("L").resize((64, 24)), dtype=np.float32).ravel()
    if a.std() < 1e-3 or b.std() < 1e-3:
        return False
    return float(np.corrcoef(a, b)[0, 1]) >= min_corr


def try_click_submit_dom(page) -> bool:
    """Apasa butonul Verify/Submit direct prin DOM (cu scroll automat daca e sub ecran)."""
    pattern = re.compile(r"^\s*(verify|submit|check|next|skip|continue)\s*$", re.I)
    try:
        btn = page.get_by_role("button", name=pattern).first
        if btn.count() > 0:
            btn.scroll_into_view_if_needed(timeout=2000)
            btn.click(timeout=3000)
            return True
    except Exception:
        pass
    return False


def decide_page_action(
    img: Image.Image,
    page_text: str,
    dom_elements: list[dict],
    history: list[str],
    vlm: VLMClient,
) -> dict:
    """Decide urmatorul pas in bucla multi-nivel (click UI, scroll, solve CAPTCHA, wait, done)."""
    w, h = img.size
    dom_str = json.dumps(dom_elements, ensure_ascii=False)
    hist_str = "\n".join(history[-6:]) if history else "None"

    prompt = (
        f"You are an autonomous web agent solving a SEQUENCE of CAPTCHA levels on a website ({w}x{h} px).\n"
        "IMPORTANT: Passing ONE level will load the NEXT level. Keep going until ALL levels are finished.\n"
        "IGNORE sidebar/banner advertisements (e.g., Grade/Pre-K ads on the right side).\n\n"
        f"RECENT ACTIONS:\n{hist_str}\n\n"
        f"VISIBLE PAGE TEXT:\n{page_text[:900]}\n\n"
        f"INTERACTIVE DOM ELEMENTS:\n{dom_str[:2800]}\n\n"
        "Choose ONE next action:\n"
        '- "done": ONLY if the entire multi-level challenge/game is 100% finished (final victory/completion page and no more CAPTCHA levels exist).\n'
        '- "wait": a transition, animation, or spinner is loading the next level.\n'
        '- "scroll_down": the CAPTCHA grid or the Verify/Submit button is partially cut off at the bottom of the screen.\n'
        '- "scroll_up": the top of the CAPTCHA or its instruction is cut off at the top of the screen.\n'
        '- "click_ui": need to click a UI button/checkbox (e.g., "I\'m not a robot" checkbox, "Verify", "Submit", "Next", "Skip", "Continue", or cookie consent).\n'
        '- "solve_captcha": an active CAPTCHA challenge is fully visible right now and needs solving.\n\n'
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "action": "done" | "wait" | "scroll_down" | "scroll_up" | "click_ui" | "solve_captcha",\n'
        '  "level_info": "<e.g. Level 2: Stop Signs>",\n'
        '  "reason": "<short>",\n'
        '  "click_point": [x, y] or null,              // for click_ui\n'
        '  "is_text_only": true/false,                 // true ONLY for pure-text CAPTCHA\n'
        '  "instruction": "<exact challenge text>",    // for solve_captcha\n'
        '  "captcha_bbox": [x1, y1, x2, y2] or null,   // STRICTLY the photo/grid squares ONLY — EXCLUDE the blue instruction banner at the top and buttons at the bottom\n'
        '  "grid_rows": <int> or null,                 // e.g. 3 or 4 if it is a square grid, else null\n'
        '  "grid_cols": <int> or null,                 // e.g. 3 or 4 if it is a square grid, else null\n'
        '  "input_point": [x, y] or null,\n'
        '  "slider_handle": [x, y] or null,\n'
        '  "slider_track_width": <int> or null,\n'
        '  "submit_point": [x, y] or null              // Verify/Submit button center if currently visible\n'
        "}"
    )
    return vlm.ask_image(img, prompt, max_tokens=420)


def save_debug_overlay(
    img: Image.Image,
    step: int,
    bbox: list[int] | None = None,
    clicks: list[tuple[float, float]] | None = None,
    drag_line: tuple[float, float, float, float] | None = None,
) -> None:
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
    vis.save(DEBUG_DIR / f"step_{step}_overlay.png")


def cell_to_page_xy(cell_idx: int, bbox: list[int], rows: int = 3, cols: int = 3) -> tuple[float, float]:
    """Converteste celula 1..(rows*cols) in coordonate (x, y) pe pagina."""
    x1, y1, x2, y2 = bbox
    cw = (x2 - x1) / float(cols)
    ch = (y2 - y1) / float(rows)
    row = (cell_idx - 1) // cols
    col = (cell_idx - 1) % cols
    return x1 + (col + 0.5) * cw, y1 + (row + 0.5) * ch


def execute_captcha_solution(
    nav: BrowserNavigator,
    full_img: Image.Image,
    step: int,
    decision: dict,
    result: dict,
) -> str:
    agent = result["prediction"]["agent"]
    sol = result["solution"]
    bbox = decision.get("captcha_bbox")
    submit_pt = decision.get("submit_point")

    clicks_log: list[tuple[float, float]] = []
    drag_log = None
    summary = f"{decision.get('level_info', '')} ({result['prediction']['label']} via {agent})"

    if agent in ("normal", "text"):
        answer = str(sol.get("answer", "")).strip()
        if not answer:
            return summary + " -> empty answer"
        pt = decision.get("input_point")
        x, y = (float(pt[0]), float(pt[1])) if pt else (None, None)
        if x is not None:
            clicks_log.append((x, y))
        print(f"  [Action] Tastez '{answer}' la {pt}")
        nav.type_text(answer, x=x, y=y, press_enter=(submit_pt is None))
        summary += f" -> typed '{answer}'"

    elif agent == "click" and bbox:
        rows = int(sol.get("rows") or decision.get("grid_rows") or 3)
        cols = int(sol.get("cols") or decision.get("grid_cols") or 3)
        total = rows * cols

        if "cells" in sol:
            for c in sol["cells"]:
                if isinstance(c, int) and 1 <= c <= total:
                    clicks_log.append(cell_to_page_xy(c, bbox, rows=rows, cols=cols))
        elif "points" in sol:
            x1, y1 = float(bbox[0]), float(bbox[1])
            for pt in sol["points"]:
                if isinstance(pt, (list, tuple)) and len(pt) == 2:
                    clicks_log.append((x1 + float(pt[0]), y1 + float(pt[1])))

        print(f"  [Action] Click pe {len(clicks_log)} puncte ({rows}x{cols}): {[(round(x), round(y)) for x, y in clicks_log]}")
        nav.click_points(clicks_log, delay_ms=250)
        summary += f" -> clicked {len(clicks_log)} cells"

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
        nav.click(sx, sy, delay_ms=900)
    elif try_click_submit_dom(nav.page):
        print("  [Action] Click automat pe Verify/Submit din DOM (cu scroll)")
        nav.page.wait_for_timeout(900)

    save_debug_overlay(full_img, step, bbox=bbox, clicks=clicks_log, drag_line=drag_log)
    return summary


def run_agent(url: str, max_steps: int = 100, headless: bool = False) -> bool:
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    weights_path = find_weights()
    print(f"[*] Incarc clasificatorul din: {weights_path}")
    orch = CaptchaOrchestrator(weights_path=weights_path)
    nav = BrowserNavigator(headless=headless)
    nav.start()

    history: list[str] = []
    tried_answers: set[str] = set()  # raspunsuri text deja incercate (resetat la alt tip de CAPTCHA)
    last_level = ""
    done_streak = 0  # Cere 2 confirmari consecutive ca sa nu se opreasca intre doua niveluri

    try:
        print(f"[*] Deschid URL: {url}")
        nav.goto(url, wait_ms=2500)

        for step in range(1, max_steps + 1):
            print(f"\n================ PASUL {step}/{max_steps} ================")
            full_img = nav.screenshot(DEBUG_DIR / f"step_{step}_raw.png")
            page_text = nav.get_page_text()
            dom_elements = extract_dom_elements(nav.page)

            decision = decide_page_action(full_img, page_text, dom_elements, history, orch.vlm)
            action = str(decision.get("action", "")).lower()
            print(f"  [Decizie] {action} | {decision.get('level_info')} | motiv: {decision.get('reason')}")

            if action == "done":
                done_streak += 1
                if done_streak >= 2:
                    print("[+] Nu mai exista niciun CAPTCHA activ — toate nivelurile au fost trecute!")
                    return True
                print("  [*] Astept 2s sa verific daca se incarca un nivel nou...")
                nav.page.wait_for_timeout(2000)
                continue

            done_streak = 0

            if action == "wait":
                nav.page.wait_for_timeout(2000)
                history.append(f"Step {step}: waited")
                continue

            if action == "scroll_down":
                print("  [Action] Scroll in jos pentru a vedea toata provocarea / butonul Verify")
                nav.scroll(300)
                history.append(f"Step {step}: scrolled down")
                continue

            if action == "scroll_up":
                print("  [Action] Scroll in sus")
                nav.scroll(-300)
                history.append(f"Step {step}: scrolled up")
                continue

            if action == "click_ui":
                pt = decision.get("click_point")
                if pt and len(pt) == 2:
                    x, y = float(pt[0]), float(pt[1])
                    print(f"  [Action] Click UI la ({x:.0f}, {y:.0f})")
                    save_debug_overlay(full_img, step, clicks=[(x, y)])
                    nav.click(x, y, delay_ms=1400)
                    history.append(f"Step {step}: clicked UI ({int(x)}, {int(y)}) - {decision.get('reason')}")
                continue

            if action == "solve_captcha":
                captcha_img = None
                level = get_level(page_text)
                if level != last_level:
                    tried_answers.clear()
                    last_level = level

                # Camp de text in pagina -> raspuns tastat: coordonatele vin din DOM, nu estimate de VLM
                text_input = find_text_input(dom_elements)
                if text_input and not decision.get("is_text_only", False):
                    submit = find_submit_button(dom_elements)
                    decision["captcha_bbox"] = locate_text_captcha(
                        dom_elements, text_input, submit, decision.get("captcha_bbox")
                    )
                    decision["input_point"] = text_input["center"]
                    if submit:
                        decision["submit_point"] = submit["center"]
                bbox = decision.get("captcha_bbox")
                if not decision.get("is_text_only", False) and bbox and len(bbox) == 4:
                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(full_img.width, x2), min(full_img.height, y2)
                    if x2 > x1 + 10 and y2 > y1 + 10:
                        captcha_img = full_img.crop((x1, y1, x2, y2))
                        captcha_img.save(DEBUG_DIR / f"step_{step}_crop.png")

                gr, gc = decision.get("grid_rows"), decision.get("grid_cols")
                grid_size = (int(gr), int(gc)) if gr and gc else None

                # Textul poate fi animat: cateva cadre diferite dau citiri independente
                frames = None
                if text_input and captcha_img is not None:
                    grid_size = None
                    frames = [captcha_img]
                    for gap_ms in (500, 800, 1100, 700):  # intervale inegale, ca sa nu prindem aceeasi faza
                        nav.page.wait_for_timeout(gap_ms)
                        frames.append(nav.screenshot().crop((x1, y1, x2, y2)))

                result = orch.dispatch(
                    img=captcha_img,
                    instruction=decision.get("instruction", ""),
                    page_text=page_text,
                    grid_size=grid_size,
                    has_text_input=text_input is not None,
                    frames=frames,
                )

                # La reincercari pe acelasi nivel nu retastam un raspuns deja respins
                sol = result["solution"]
                if result["prediction"]["agent"] == "normal" and sol.get("candidates"):
                    fresh = [c for c in sol["candidates"] if c.upper() not in tried_answers]
                    if fresh:
                        sol["answer"] = fresh[0]
                    tried_answers.add(str(sol["answer"]).upper())
                else:
                    tried_answers.clear()
                print("  [Predict]", result["prediction"])
                print("  [Solve]  ", result["solution"])

                summary = execute_captcha_solution(nav, full_img, step, decision, result)
                nav.page.wait_for_timeout(1800)

                # Raspuns respins si acelasi CAPTCHA inca pe ecran -> tastam direct urmatorul candidat,
                # fara sa mai intrebam VLM-ul (un pas complet per candidat ar fi mult mai lent)
                if result["prediction"]["agent"] == "normal" and captcha_img is not None:
                    box = (x1, y1, x2, y2)
                    for cand in sol.get("candidates", []):
                        if cand.upper() in tried_answers:
                            continue
                        now_img = nav.screenshot()
                        if not find_text_input(extract_dom_elements(nav.page)):
                            break
                        # Imaginea se unduieste, deci comparam nivelul; imaginea doar daca pagina nu are nivel
                        if level:
                            if get_level(nav.get_page_text()) != level:
                                break
                        elif not same_captcha(captcha_img, now_img.crop(box)):
                            break
                        tried_answers.add(cand.upper())
                        sol["answer"] = cand
                        print(f"  [Retry] '{cand}' (raspunsul anterior a fost respins)")
                        summary = execute_captcha_solution(nav, now_img, step, decision, result)
                        nav.page.wait_for_timeout(500)

                history.append(f"Step {step}: {summary}")
                continue

            print("  [!] Actiune necunoscuta:", decision)
            nav.page.wait_for_timeout(1000)

        print("[-] S-a atins limita maxima de pasi.")
        return False
    finally:
        input("\nApasa Enter pentru a inchide browserul...")
        nav.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Utilizare: python main.py "https://neal.fun/not-a-robot"')
        sys.exit(1)
    run_agent(sys.argv[1])