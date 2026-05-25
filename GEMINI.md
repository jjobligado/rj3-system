# Project Mandates: Mobile Responsiveness Phase

## Scope and Boundaries
This document defines the strict operational boundaries for the UI refactoring and mobile responsiveness phase of the ROI Image Compression System.

### 🛑 STRICT RESTRICTIONS
- **BACKEND IS OFF-LIMITS:** Under no circumstances should any file within the `BACKEND/` directory be modified.
- **ML LOGIC:** The YOLOv11n detection modules and MLP decision engines are core system components and must **NEVER** be altered during UI refactoring.
- **API INTEGRITY:** Do not change API endpoint signatures or expected data formats in the frontend that would necessitate backend changes.

### ✅ TARGET ARTIFACTS
Modifications are strictly limited to the following Frontend-Only artifacts:
- `FRONTEND/css/styles.css`
- `FRONTEND/*.php` (HTML structure only)
- `FRONTEND/js/*.js` (Client-side display logic only)

## Mobile Responsiveness Roadmap
The following pages must be addressed to ensure full functionality on viewports ranging from 320px to 1024px:

1. **Home / Upload Page (`index.php`)**
   - Reflow the drag-and-drop zone.
   - Adjust the settings sidebar to stack or collapse.
2. **Dashboard (`dashboard.php`)**
   - Stack statistics cards vertically.
   - Ensure the live processing table is scrollable or simplified.
3. **Processing Screens (`processing.php` & `processing-batch.php`)**
   - Scale the progress rings dynamically.
   - Stack step-by-step progress indicators.
4. **Results View (`results.php`)**
   - Convert side-by-side comparison to a vertical stack.
   - Reflow the multi-image sidebar into a bottom or top horizontal slider.
5. **ROI Mask Editor (`edit-mask.php`)**
   - Implement responsive canvas scaling.
   - Adjust brush and tool controls for touch-friendly targets.

---
*Note: This file serves as a foundational mandate and takes precedence over general defaults.*
