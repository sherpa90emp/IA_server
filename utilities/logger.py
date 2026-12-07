import logging
import csv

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

handlerLogReq = logging.FileHandler("./logs/request.log", encoding="utf-8")
handlerLogReq.addFilter(JarvisLog())
handlerLogReq.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

logReq = logging.getLogger("jarvisReq")
logReq.setLevel(logging.DEBUG)
logReq.addHandler(handlerLogReq)

def log_benchmark_row(row: list):
    path = "./logs/jarvis_bench.csv"
    new = not Path(path).exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["Timestamp", "Prompt Lenght", "MTP", "Think time", "Think token", "Think t/s", "Generation time", "Generation token", "Generation t/s"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), *row])
