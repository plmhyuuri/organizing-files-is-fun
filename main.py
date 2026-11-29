import argparse
import json
from pathlib import Path
import shutil
from extractor import extract_text
from ml_classifier import predict_category, train_model

TARGET_DIR = Path.home() / "test_organizer"
HISTORY_FILE = Path.home() / ".local/share/file_sorter_history.json"

RULES = {
    "SAT": ["sat ", "sat_", "collegeboard", "bluebook"],
    "IELTS": ["ielts", "reading passage 1"],
    "School": ["khối 10", "học kì", "chki", "ck1", "10a2"],
}

def classify_file(filepath: Path, text: str) -> tuple[str, str]:
  """Returns (folder_name, reason) using Rules first, then ML fallback."""
  combined = f"{filepath.name}\n{text}".lower()

  if "vinfocus" in combined:
    return "Others", "rule:vinfocus"

  # 1. Fast deterministic rules first
  for folder_name, keywords in RULES.items():
    for kw in keywords:
      if kw in combined:
        return folder_name, f"rule:{kw}"

  # 2. Fall back to your trained scikit-learn model!
  ml_label, confidence = predict_category(filepath, text)
  return ml_label, f"ml:{confidence:.0%}"


def get_unique_destination(dest_folder: Path, filename: str) -> Path:
  """Prevents overwriting if a file with the same name already exists."""
  dest_path = dest_folder / filename
  counter = 1
  while dest_path.exists():
    dest_path = dest_folder / f"{dest_path.stem}_{counter}{dest_path.suffix}"
    counter += 1
  return dest_path


def organize(dry_run: bool = True):
  moves = []

  for item in sorted(TARGET_DIR.iterdir()):
    if not item.is_file():
      continue

    text = extract_text(item, max_chars=1000)
    category, reason = classify_file(item, text)
    dest_folder = TARGET_DIR / category
    dest_folder.mkdir(exist_ok=True)
    dest_path = get_unique_destination(dest_folder, item.name)

    if dry_run:
      print(
            f"[DRY RUN] {item.name}\n       -> {category}/{dest_path.name} "
            f" ({reason})"
          )
    else:
      shutil.move(str(item), str(dest_path))
      moves.append({"src": str(item), "dst": str(dest_path)})
      print(f"[MOVED]   {item.name} -> {category}/{dest_path.name}")

  if not dry_run and moves:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(
        json.dumps(moves, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved {len(moves)} moves to undo log.")


def undo():
  if not HISTORY_FILE.exists():
    print("Nothing to undo.")
    return

  moves = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
  for move in reversed(moves):
    src, dst = Path(move["src"]), Path(move["dst"])
    if dst.exists():
      shutil.move(str(dst), str(src))
      print(f"[RESTORED] {dst.name} -> {src.parent.name}/")

  HISTORY_FILE.unlink()
  print("Undo complete.")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Sort study files.")
  parser.add_argument(
      "--run", action="store_true", help="Actually move files (default is dry-run)"
  )
  parser.add_argument(
      "--undo", action="store_true", help="Undo the last organization batch"
  )
  parser.add_argument(
      "--train", action="store_true", help="Train ML model from sorted folders"
  )
  args = parser.parse_args()

  if args.train:
    train_model(TARGET_DIR)
  elif args.undo:
    undo()
  else:
    organize(dry_run=not args.run)