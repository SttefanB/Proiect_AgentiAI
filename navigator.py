# navigator.py
import io
import time
from pathlib import Path
from typing import Optional

from PIL import Image
from playwright.sync_api import BrowserContext, Page, sync_playwright

try:
    from config import VIEWPORT_HEIGHT, VIEWPORT_WIDTH
except ImportError:
    VIEWPORT_WIDTH, VIEWPORT_HEIGHT = 1280, 720


class BrowserNavigator:
    """Browser persistent Playwright cu unelte de navigare si interactiune UI."""

    def __init__(self, profile_dir: str = "./browser_profile", headless: bool = False):
        self.profile_dir = str(Path(profile_dir).resolve())
        self.headless = headless
        self._playwright = None
        self.context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None

    def start(self) -> Page:
        self._playwright = sync_playwright().start()
        self.context = self._playwright.chromium.launch_persistent_context(
            user_data_dir=self.profile_dir,
            headless=self.headless,
            viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
            args=["--disable-blink-features=AutomationControlled"],
        )
        self.page = self.context.pages[0] if self.context.pages else self.context.new_page()
        return self.page

    def goto(self, url: str, wait_ms: int = 1500) -> None:
        self.page.goto(url, wait_until="domcontentloaded", timeout=30000)
        self.page.wait_for_timeout(wait_ms)

    def screenshot(self, save_path: Optional[str | Path] = None) -> Image.Image:
        raw_bytes = self.page.screenshot(type="png")
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        if save_path is not None:
            img.save(save_path)
        return img

    def crop_region(self, x1: int, y1: int, x2: int, y2: int) -> Image.Image:
        """Decupeaza zona captcha-ului din screenshot pentru clasificator si solver."""
        img = self.screenshot()
        return img.crop((max(0, x1), max(0, y1), min(img.width, x2), min(img.height, y2)))

    def get_page_text(self) -> str:
        """Extrage textul vizibil din pagina (pentru captcha-uri pur text si instructiuni)."""
        return self.page.inner_text("body")

    def click(self, x: float, y: float, delay_ms: int = 250) -> None:
        self.page.mouse.move(x, y, steps=8)
        self.page.mouse.click(x, y)
        self.page.wait_for_timeout(delay_ms)

    def click_points(self, points: list[tuple[float, float]], delay_ms: int = 300) -> None:
        """Click secvential pe mai multe coordonate (grid / selectie / ordine litere)."""
        for x, y in points:
            self.click(x, y, delay_ms=delay_ms)

    def drag(
        self,
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        steps: int = 25,
    ) -> None:
        """Miscare lina de tip drag-and-drop (pentru sliding-block, rotation-block, sliders)."""
        self.page.mouse.move(start_x, start_y)
        self.page.mouse.down()
        self.page.wait_for_timeout(100)
        for i in range(1, steps + 1):
            t = i / steps
            cur_x = start_x + (end_x - start_x) * t
            cur_y = start_y + (end_y - start_y) * t
            self.page.mouse.move(cur_x, cur_y)
            time.sleep(0.015)
        self.page.wait_for_timeout(100)
        self.page.mouse.up()
        self.page.wait_for_timeout(300)

    def type_text(
        self,
        text: str,
        x: Optional[float] = None,
        y: Optional[float] = None,
        clear_first: bool = True,
        press_enter: bool = False,
    ) -> None:
        if x is not None and y is not None:
            self.click(x, y, delay_ms=150)
        if clear_first:
            self.page.keyboard.press("Control+A")
            self.page.keyboard.press("Backspace")
        self.page.keyboard.type(text, delay=40)
        if press_enter:
            self.page.keyboard.press("Enter")
            self.page.wait_for_timeout(500)

    def scroll(self, dy: int = 400) -> None:
        self.page.mouse.wheel(0, dy)
        self.page.wait_for_timeout(300)

    def close(self) -> None:
        if self.context:
            self.context.close()
        if self._playwright:
            self._playwright.stop()


if __name__ == "__main__":
    nav = BrowserNavigator(headless=False)
    nav.start()
    nav.goto("https://example.com")
    img = nav.screenshot("test_screen.png")
    print("Screenshot salvat:", img.size)
    nav.close()