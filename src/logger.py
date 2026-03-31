import csv
import os
from datetime import datetime


class IncidentLogger:
    def __init__(self, filename="logs/incidents.csv"):
        self.filename = filename
        os.makedirs(os.path.dirname(self.filename), exist_ok=True)

        if not os.path.exists(self.filename):
            with open(self.filename, mode="w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["timestamp", "status", "details"])

    def log(self, status, details):
        with open(self.filename, mode="a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                status,
                details
            ])