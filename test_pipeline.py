# test_pipeline.py
import sys
from pathlib import Path
from PIL import Image

from orchestrator import CaptchaOrchestrator

if len(sys.argv) < 2:
    print("Utilizare: python test_pipeline.py <cale_imagine> [instructiune]")
    sys.exit(1)

img_path = Path(sys.argv[1])
instruction = sys.argv[2] if len(sys.argv) > 2 else ""

orch = CaptchaOrchestrator("artifacts_robust/captcha_classifier_robust.pt")
img = Image.open(img_path).convert("RGB")

result = orch.dispatch(img, instruction=instruction)
print("Predictie:", result["prediction"])
print("Solutie:  ", result["solution"])