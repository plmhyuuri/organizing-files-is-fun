from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from extractor import extract_text

MODEL_PATH = Path.home() / ".local/share/file_sorter_model.joblib"


def train_model(base_dir: Path):
  """Scans subfolders in base_dir and trains a TF-IDF + LogisticRegression model."""
  texts = []
  labels = []

  # Loop through each category folder (SAT, IELTS, School, Others)
  for category_dir in sorted(base_dir.iterdir()):
    if not category_dir.is_dir() or category_dir.name.startswith("."):
      continue

    for file in category_dir.iterdir():
      if not file.is_file():
        continue

      content = extract_text(file, max_chars=1500)
      # Combine filename + extracted content so the model learns from both
      combined = f"{file.stem} {content}".strip()
      if combined:
        texts.append(combined)
        labels.append(category_dir.name)

  unique_classes = set(labels)
  if len(unique_classes) < 2:
    print(
        "[ERROR] Need at least 2 non-empty category folders to train a model."
    )
    return

  # Build an ML pipeline: Text -> TF-IDF scores -> Probability Classifier
  pipeline = Pipeline([
      (
          "tfidf",
          TfidfVectorizer(
              ngram_range=(1, 2),  # Learns single words AND 2-word phrases
              max_features=3000,  # Keeps model tiny and fast
              sublinear_tf=True,  # Dampens repeated words inside long docs
          ),
      ),
      ("clf", LogisticRegression(max_iter=1000)),
  ])

  pipeline.fit(texts, labels)

  MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
  joblib.dump(pipeline, MODEL_PATH)
  print(
      f"[TRAINED] Learned from {len(texts)} files across"
      f" {len(unique_classes)} folders."
  )
  print(f"[SAVED]   Model stored at {MODEL_PATH}")


def predict_category(
    filepath: Path, text: str, threshold: float = 0.55
) -> tuple[str, float]:
  """Predicts (folder_name, confidence). Returns ('Others', confidence) if unsure."""
  if not MODEL_PATH.exists():
    return "Others", 0.0

  pipeline = joblib.load(MODEL_PATH)
  combined = f"{filepath.stem} {text}".strip()

  # predict_proba returns probability for each folder, e.g. [0.05, 0.12, 0.78, 0.05]
  probs = pipeline.predict_proba([combined])[0]
  best_idx = probs.argmax()
  best_label = pipeline.classes_[best_idx]
  confidence = float(probs[best_idx])

  if confidence < threshold:
    return "Others", confidence

  return best_label, confidence