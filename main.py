# ============================================
# main.py
# Entry point - run this to start the app
# Usage: python main.py
# ============================================
import cv2
import sys
import os

# Add app directory to path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app'))

from app.src.detector     import Detector
from app.src.camera       import Camera
from app.src.preprocessor import Preprocessor
from app.src.utils        import FPSCounter, PredictionLogger, save_screenshot
from app.ui.display       import Display
from app.config.config    import KEY_QUIT, KEY_SCREENSHOT, KEY_PAUSE, KEY_RESET


def main():
    print("=" * 50)
    print("  SIGN LANGUAGE DETECTOR")
    print("=" * 50)

    # ── Initialize all components ────────────────────────
    try:
        detector     = Detector()
        camera       = Camera()
        preprocessor = Preprocessor()
        display      = Display()
        fps_counter  = FPSCounter()
        logger       = PredictionLogger()
    except Exception as e:
        print(f"Startup error: {e}")
        sys.exit(1)

    # ── State variables ───────────────────────────────────
    paused          = False
    flash_frames    = 0
    last_label      = "..."
    last_confidence = 0.0
    last_top_k      = [("...", 0.0)] * 3
    num_classes     = detector.num_classes

    print("\nApp started! Press Q to quit.\n")

    # ── Main detection loop ───────────────────────────────
    while True:
        # Read frame
        ret, frame = camera.read()
        if not ret:
            print("Failed to read frame - exiting")
            break

        # Flip frame horizontally (mirror effect)
        frame = camera.flip(frame)

        # Update FPS
        fps = fps_counter.update()

        # ── Detect unless paused ──────────────────────────
        if not paused:
            try:
                roi, preprocessed  = preprocessor.preprocess_frame(frame)
                label, confidence, top_k_preds = detector.predict(preprocessed)

                # Update last known values
                last_label      = label
                last_confidence = confidence
                last_top_k      = top_k_preds

                # Log high confidence predictions
                if confidence >= 0.85 and label != "...":
                    logger.log(label, confidence)

            except Exception as e:
                print(f"Prediction error: {e}")
                last_label = "Error"

        # ── Render UI ─────────────────────────────────────
        if flash_frames > 0:
            frame = display.draw_screenshot_flash(frame)
            flash_frames -= 1
        else:
            frame = display.render(
                frame,
                label       = last_label,
                confidence  = last_confidence,
                top_k_preds = last_top_k,
                fps         = fps_counter.get_fps(),
                num_classes = num_classes,
                paused      = paused
            )

        # ── Show frame ────────────────────────────────────
        cv2.imshow("Sign Language Detector", frame)

        # ── Handle keyboard input ─────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == KEY_QUIT:
            print("Quitting...")
            break

        elif key == KEY_SCREENSHOT:
            save_screenshot(frame, last_label)
            flash_frames = 5

        elif key == KEY_PAUSE:
            paused = not paused
            status = "PAUSED" if paused else "RESUMED"
            print(f"App {status}")

        elif key == KEY_RESET:
            detector.reset_buffer()
            print("Prediction buffer reset")

        # Exit if window is closed
        if cv2.getWindowProperty(
            "Sign Language Detector", cv2.WND_PROP_VISIBLE
        ) < 1:
            break

    # ── Cleanup ───────────────────────────────────────────
    camera.release()
    cv2.destroyAllWindows()
    print("App closed.")


if __name__ == "__main__":
    main()
