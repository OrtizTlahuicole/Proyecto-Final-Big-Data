import sys
import csv
import math
from datetime import datetime

lector = csv.reader(sys.stdin)
escritor = csv.writer(sys.stdout, lineterminator="\n")

for fila in lector:
    if not fila or fila[0] in ("id", "fecha"):
        continue

    try:
        if len(fila) != 6:
            continue

        if any(not campo.strip() for campo in fila):
            continue

        velocidad = float(fila[5])
        fecha = datetime.strptime(fila[1], "%Y-%m-%d %H:%M")

        if not math.isfinite(velocidad):
            continue

        if 0 < velocidad <= 150:
            escritor.writerow([
                fila[0],
                fila[1],
                fila[2],
                fila[3],
                fila[4],
                velocidad,
                fecha.hour,
                fecha.weekday()
            ])

    except (ValueError, IndexError):
        continue
