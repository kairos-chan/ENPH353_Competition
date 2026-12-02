import threading
from collections import Counter
from difflib import SequenceMatcher

import keras
import numpy as np

from line_follow_pkg import clue_reader

NORMALIZE = True              # must match training (letters are divided by 255)

TEAM_NAME = "team9"
TEAM_PASSWORD = "password"   # <-- put the real team password here

CLUE_TYPES = ["SIZE", "VICTIM", "CRIME", "TIME", "PLACE", "MOTIVE", "WEAPON", "BANDIT"]
MIN_MATCH = 0.7               # how similar a read top word must be to a clue type (0-1) to count
MIN_VOTES = 2                 # photos of a set that need to agree on an ID before publishing

START_ID = 0                  # clue ID that starts the competition timer
STOP_ID = -1                  # clue ID that stops it


def timer_message(clue_id):
  """'team,password,0,NA' starts the timer, 'team,password,-1,NA' stops it."""
  return f"{TEAM_NAME},{TEAM_PASSWORD},{clue_id},NA"


def index_to_char(index):
  return str(index - 26) if index >= 26 else chr(index + 65)


def match_clue_type(word):
  # maps a top-row word to the clue id and its similarity. clue_id is None if no good match.
  word = word.strip().upper()
  if not word:
    return None, 0.0
  best_id, best_score = None, 0.0
  for i, clue in enumerate(CLUE_TYPES):
    score = SequenceMatcher(None, word, clue).ratio()
    if score > best_score:
      best_id, best_score = i + 1, score
  if best_score < MIN_MATCH:
    return None, best_score
  return best_id, best_score


class ClueClassifier:

  def __init__(self, model_path):
    self.model = keras.saving.load_model(model_path)
    self.published_ids = set()          # clue IDs already published, so we don't publish the same clue twice
    self.last_status = ""               # human-readable result of the last read_board call (for logging)
    self.last_clue_id = None            # clue ID of the last message read_board returned (None if it returned None)
    self._lock = threading.Lock()

  def read_word(self, letters):
    """letters: list of 56x40 uint8 crops; None = blank cell between words -> a space."""
    real = [l for l in letters if l is not None]
    if not real:
      return ""
    batch = np.array(real, dtype=np.float32)
    if NORMALIZE:
      batch /= 255.0
    batch = np.expand_dims(batch, axis=-1)                
    preds = self.model.predict(batch, verbose=0)
    chars = iter(index_to_char(int(i)) for i in np.argmax(preds, axis=-1))
    return "".join(" " if l is None else next(chars) for l in letters).strip()

  def read_image(self, img):
    """img: raw BGR camera photo -> (top word, bottom word)."""
    top, bot = clue_reader.extract_letters_from_image(img, hue=120)
    return self.read_word(top), self.read_word(bot)

  def read_board(self, photos):
    """Reads every photo of one clueboard and returns the message to publish on /score_tracker:

        "team,password,clue_id,clue_value"

    The clue ID comes from the top row (matched to CLUE_TYPES), the clue value is the bottom row,
    and both are majority-voted over the photos. Returns None (and sets self.last_status) when
    there is nothing to publish: unreadable photos, not enough agreement, or that clue ID was
    already published.
    """
    self.last_clue_id = None
    reads = []                                              
    for p in photos:
      try:
        top, bot = self.read_image(p)
      except Exception as e:
        # one bad photo (no board found, bad warp,etc)
        print(f'Skipping a photo, reading failed: {e}')
        continue
      clue_id, score = match_clue_type(top)
      if clue_id is not None and bot:
        reads.append((clue_id, score, bot))

    if not reads:
      self.last_status = "No readable clue in this set of photos."
      return None

    # majority vote on the clue ID, then on the value among those photos
    clue_id, votes = Counter(r[0] for r in reads).most_common(1)[0]
    if votes < MIN_VOTES:
      self.last_status = (f"Only {votes} photo(s) agree on clue ID {clue_id} "
                          f"(need {MIN_VOTES}); not publishing.")
      return None
    value = Counter(r[2] for r in reads if r[0] == clue_id).most_common(1)[0][0]

    with self._lock:
      if clue_id in self.published_ids:
        self.last_status = f"Clue ID {clue_id} ({CLUE_TYPES[clue_id - 1]}) already published; skipping."
        return None
      self.published_ids.add(clue_id)

    self.last_clue_id = clue_id
    self.last_status = f"Clue ID {clue_id} ({CLUE_TYPES[clue_id - 1]}): '{value}' ({votes}/{len(photos)} photos)"
    return f"{TEAM_NAME},{TEAM_PASSWORD},{clue_id},{value}"