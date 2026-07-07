# Smart Trash to Cash

An AI-powered waste classification and rewards web app: upload a photo of an
item, get an instant material classification, disposal/reuse/compost
guidance, an environmental impact estimate, and reward coins — plus a live
dashboard and leaderboard.

## Quick start

```bash
cd smart-trash-to-cash
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

## About the AI model

The app looks for a trained Keras model at `model/waste_classifier_model.h5`
on startup:

- **If found** (and `tensorflow` is installed — uncomment it in
  `requirements.txt`), it's loaded and used directly for inference. Your
  model's output classes must be ordered as:
  `["paper", "cardboard", "glass", "metal", "plastic", "trash"]`
  (see `CLASS_NAMES` in `app.py`).
- **If not found**, the app automatically falls back to a built-in
  computer-vision heuristic classifier (color, saturation, brightness and
  edge-texture analysis via Pillow/NumPy in `app.py`'s
  `predict_with_heuristic()`). This makes the whole app fully functional
  right away, with no placeholder or fake data — every prediction is
  computed live from the image you upload.

To swap in your own trained model, just drop the `.h5` file into `model/`
and restart the server.

## Project structure

```
smart-trash-to-cash/
├── app.py                  Flask backend, routes, waste knowledge base, classifier
├── requirements.txt
├── templates/
│   └── index.html          Full single-page site (all sections)
├── static/
│   ├── css/style.css       Theme, glassmorphism, animations, dark mode
│   ├── js/script.js        Upload flow, charts, confetti, counters, dark mode
│   ├── uploads/            Uploaded images are saved here
│   └── images/
└── model/
    └── waste_classifier_model.h5   (optional — drop your trained model here)
```

## Routes

| Route             | Method | Purpose                                              |
|--------------------|--------|-------------------------------------------------------|
| `/`                | GET    | Renders the site with live stats/leaderboard/history  |
| `/predict`         | POST   | Accepts an image, returns the AI classification JSON  |
| `/dashboard-data`  | GET    | JSON feed the dashboard polls after each new upload   |

## Notes

- Upload history and the "total uploads/rewards" stats are stored in memory
  and reset when the server restarts. Swap in a database (SQLite/Postgres)
  for persistence in production.
- The leaderboard is seeded with sample users — wire it to real user
  accounts when you add authentication.
- Dark mode follows the system preference on load and can be toggled from
  the navbar.
