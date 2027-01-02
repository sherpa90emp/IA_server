import logging
import csv
import json

from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

class JarvisLog(logging.Filter):
    def filter(self, record):
        return record.levelno == logging.DEBUG or record.levelno >= logging.ERROR

    Path("./logs").mkdir(exist_ok=True)

handlerLog = logging.FileHandler("./logs/jarvis.log", encoding="utf-8")
handlerLog.addFilter(JarvisLog())
handlerLog.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

log = logging.getLogger("jarvis")
log.setLevel(logging.DEBUG)
log.addHandler(handlerLog)

class LogPerChat:
    def __init__(self, path="./logs/request.log"):
        self.path = path
        self.chat_id = None
        self.handler = None
        self.logger = logging.getLogger("jarvisReq")
        self.logger.setLevel(logging.DEBUG)

    def _riapri(self):
        if self.handler:
            self.logger.removeHandler(self.handler)
            self.handler.close()
        self.handler = logging.FileHandler(self.path, mode="w", encoding="utf-8")
        self.handler.addFilter(JarvisLog())
        self.handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        self.logger.addHandler(self.handler)

    def log(self, chat_id, data):
        if chat_id and chat_id != self.chat_id:
            self.chat_id = chat_id
            self._riapri()
        elif self.handler is None:
            self._riapri()
        self.logger.debug(f"Request: " + json.dumps(data, indent=2, ensure_ascii=False))

logReq = LogPerChat()

class LogTools:
    def __init__(self, path="./logs/tools.log"):
        self.path = path
        self.logger = logging.getLogger("jarvisTools")
        self.logger.setLevel(logging.DEBUG)

        if not self.logger.handlers:
            self.handler = logging.FileHandler(self.path, mode="a", encoding="utf-8")
            self.handler.addFilter(JarvisLog())
            self.handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            self.logger.addHandler(self.handler)

    def debug(self, msg, *args, **kwargs):
        self.logger.debug(msg, *args, **kwargs)

logTools = LogTools()

def log_benchmark_row(row: list):
    path = "./logs/jarvis_bench.csv"
    new = not Path(path).exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["Timestamp", "Model", "Prompt Lenght", "MTP", "Think time", "Think token", "Think t/s", "Generation time", "Generation token", "Generation t/s", "VRAM GPU1", "TEMP GPU1", "VRAM GPU2", "TEMP GPU2"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), *row])
