"""Smoke test for the detector-aware humanizer loop (temporary)."""
import time

from ai_engine.adversarial import HumanizerLoop
from ai_engine.engine import build_engine
from ai_engine.lexicon import load_lexicon
from detection_engine.service import DetectionService

TEXT = (
    "It is important to note that artificial intelligence has revolutionized "
    "the landscape of modern education. Moreover, students can now access "
    "personalized materials, and educators leverage data-driven insights to "
    "improve outcomes. In conclusion, it is worth noting that these tools play "
    "a crucial role in unlocking the potential of every learner."
)

t0 = time.time()
engine = build_engine(load_lexicon())
print("engine ready", round(time.time() - t0, 2), flush=True)
t0 = time.time()
detector = DetectionService()
print("detector ready", round(time.time() - t0, 2), flush=True)
t0 = time.time()
print("initial score:", detector.score(TEXT), round(time.time() - t0, 2), flush=True)
loop = HumanizerLoop(engine, detector)
t0 = time.time()
result = loop.humanize_until_human(TEXT, target_ai_probability=30, max_attempts=6)
print("loop done", round(time.time() - t0, 2), flush=True)

print("before:", result.ai_probability_before, "after:", result.ai_probability_after,
      "target:", result.target_ai_probability)
print("stop_reason:", result.stop_reason)
print("attempts:", len(result.attempts))
for a in result.attempts:
    print(f"  attempt {a.attempt} [{a.mode}/{a.rewrite_level}] seed={a.seed} "
          f"ai={a.ai_probability} quality={a.quality_status} note={a.note!r}")
print("RESULT:\n", result.text)

print("before:", result.ai_probability_before, "after:", result.ai_probability_after,
      "target:", result.target_ai_probability)
print("stop_reason:", result.stop_reason)
print("attempts:", len(result.attempts))
for a in result.attempts:
    print(f"  attempt {a.attempt} [{a.mode}/{a.rewrite_level}] seed={a.seed} "
          f"ai={a.ai_probability} quality={a.quality_status} note={a.note!r}")
print("RESULT:\n", result.text)
